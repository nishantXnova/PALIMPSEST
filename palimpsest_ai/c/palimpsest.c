/*
 * Palimpsest native CPU runtime (v1, Hebbian rule, batch size 1).
 *
 * A single self-contained C11 translation unit: JSON-in-header binary parsing
 * for PALMDL1 models and PALSTS1 streaming state, CRC32 validation, and the
 * exact per-token fast-weight recurrence used by the PyTorch streaming path:
 *
 *   y_h = g_h * (S_h q_h) + w_h * (q_h . prev_h) * v_h
 *   S_h <- g_h * S_h + w_h * (v_h outer prev_h)
 *   prev_h <- k_h
 *
 * No Python, PyTorch, threads, or third-party libraries are required, so the
 * same file builds on desktop CPUs and with an Android NDK / Termux clang.
 * This is intentionally a reference-friendly edge runtime, not a tuned mobile
 * kernel; see docs/NATIVE_RUNTIME.md for measured parity and limits.
 */
#include "palimpsest.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAL_MODEL_MAGIC "PALMDL1\n"
#define PAL_STATE_MAGIC "PALSTS1\n"
#define PAL_HEADER_SIZE 24u

static char g_last_error[512];

static void pal_errorf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
}

const char *pal_last_error(void) {
    return g_last_error;
}

static void pal_clear_error(void) {
    g_last_error[0] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Basic I/O and portable little-endian helpers                              */
/* ------------------------------------------------------------------------- */

static int pal_host_is_little(void) {
    uint16_t x = 1;
    return *(const unsigned char *)&x == 1;
}

static uint32_t pal_u32le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t pal_u64le(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (8 * i);
    return v;
}

static void pal_write_u32le(unsigned char *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (unsigned char)((v >> (8 * i)) & 0xffu);
}

static void pal_write_u64le(unsigned char *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (unsigned char)((v >> (8 * i)) & 0xffu);
}

static uint32_t pal_crc32(const unsigned char *data, size_t len, uint32_t crc) {
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static int pal_read_file(const char *path, unsigned char **out, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        pal_errorf("cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        pal_errorf("cannot seek %s", path);
        fclose(f);
        return -1;
    }
    long n = ftell(f);
    if (n < 0) {
        pal_errorf("cannot measure %s", path);
        fclose(f);
        return -1;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        pal_errorf("cannot rewind %s", path);
        fclose(f);
        return -1;
    }
    size_t len = (size_t)n;
    unsigned char *buf = (unsigned char *)malloc(len ? len : 1);
    if (!buf) {
        pal_errorf("out of memory reading %s (%zu bytes)", path, len);
        fclose(f);
        return -1;
    }
    if (len && fread(buf, 1, len, f) != len) {
        pal_errorf("short read on %s", path);
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out = buf;
    *out_len = len;
    return 0;
}

static int pal_write_all(FILE *f, const void *buf, size_t len) {
    return len == 0 || fwrite(buf, 1, len, f) == len;
}

/* ------------------------------------------------------------------------- */
/* Minimal JSON reader (only for our own compact, unescaped headers)         */
/* ------------------------------------------------------------------------- */

static const char *pal_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

/* Find "key" followed by ':' and return the first character of its value. */
static const char *pal_find_key(const char *start, const char *end, const char *key) {
    size_t klen = strlen(key);
    if (!start || !end || end <= start) return NULL;
    for (const char *p = start; p + klen + 2 <= end; p++) {
        if (*p != '"') continue;
        if (memcmp(p + 1, key, klen) != 0) continue;
        if (p[1 + klen] != '"') continue;
        const char *q = pal_skip_ws(p + klen + 2, end);
        if (q < end && *q == ':') {
            return pal_skip_ws(q + 1, end);
        }
    }
    return NULL;
}

/* Parse a JSON string without escapes into out (optional, capacity checked). */
static int pal_parse_string(const char *p, const char *end, char *out, size_t cap) {
    if (!p || p >= end || *p != '"') return -1;
    p++;
    size_t len = 0;
    while (p < end) {
        unsigned char c = (unsigned char)*p++;
        if (c == '"') {
            if (out && cap) out[len] = '\0';
            return (int)len;
        }
        if (c == '\\' || c < 0x20) return -1; /* our headers contain plain ASCII */
        if (out) {
            if (len + 1 >= cap) return -1;
            out[len] = (char)c;
        }
        len++;
    }
    return -1;
}

static int pal_json_string_equals(const char *h, const char *end, const char *key,
                                  const char *expected) {
    const char *p = pal_find_key(h, end, key);
    if (!p) return -1;
    char buf[64];
    int n = pal_parse_string(p, end, buf, sizeof(buf));
    if (n < 0) return -1;
    return strcmp(buf, expected) == 0 ? 0 : -1;
}

static int pal_json_get_int(const char *h, const char *end, const char *key,
                            long long *out) {
    const char *p = pal_find_key(h, end, key);
    if (!p || p >= end) return -1;
    if (end - p >= 4 && memcmp(p, "true", 4) == 0) {
        *out = 1;
        return 0;
    }
    if (end - p >= 5 && memcmp(p, "false", 5) == 0) {
        *out = 0;
        return 0;
    }
    if (end - p >= 4 && memcmp(p, "null", 4) == 0) return -1;
    errno = 0;
    char *ep = NULL;
    long long v = strtoll(p, &ep, 10);
    if (ep == p || ep > end || errno == ERANGE) return -1;
    *out = v;
    return 0;
}

static int pal_json_get_double(const char *h, const char *end, const char *key,
                               double *out) {
    const char *p = pal_find_key(h, end, key);
    if (!p || p >= end) return -1;
    errno = 0;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (ep == p || ep > end || errno == ERANGE) return -1;
    *out = v;
    return 0;
}

/* Return the matching close delimiter for an opening delimiter at p. */
static const char *pal_match_delim(const char *p, const char *end, char open, char close) {
    if (!p || p >= end || *p != open) return NULL;
    int depth = 0;
    int in_str = 0;
    for (; p < end; p++) {
        char c = *p;
        if (in_str) {
            if (c == '\\') {
                if (p + 1 < end) p++;
            } else if (c == '"') {
                in_str = 0;
            }
            continue;
        }
        if (c == '"') {
            in_str = 1;
        } else if (c == open) {
            depth++;
        } else if (c == close) {
            depth--;
            if (depth == 0) return p;
        }
    }
    return NULL;
}

static int pal_parse_int_array(const char *p, const char *end, int *dims,
                               int max_dims, int *out_ndim) {
    if (!p || p >= end || *p != '[') return -1;
    p++;
    int ndim = 0;
    for (;;) {
        p = pal_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == ']') {
            p++;
            break;
        }
        if (ndim >= max_dims) return -1;
        const char *start = p;
        while (p < end && isdigit((unsigned char)*p)) p++;
        if (p == start) return -1;
        char tmp[24];
        size_t n = (size_t)(p - start);
        if (n >= sizeof(tmp)) return -1;
        memcpy(tmp, start, n);
        tmp[n] = '\0';
        long long v = strtoll(tmp, NULL, 10);
        if (v < 0 || v > INT_MAX) return -1;
        dims[ndim++] = (int)v;
        p = pal_skip_ws(p, end);
        if (p < end && *p == ',') {
            p++;
            continue;
        }
        if (p < end && *p == ']') {
            p++;
            break;
        }
        return -1;
    }
    if (ndim == 0) return -1;
    *out_ndim = ndim;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Tensor table parser shared by model and state headers                     */
/* ------------------------------------------------------------------------- */

typedef struct {
    char name[192];
    char dtype[16];
    int ndim;
    int dims[4];
    size_t offset;
    size_t nbytes;
    int layer;
    char slot[8];
    float *data;
} PalRawTensor;

static void pal_free_raws(PalRawTensor *tensors) {
    free(tensors);
}

static int pal_parse_tensors(const char *header, const char *hend, size_t payload_len,
                             int want_layer_slot, PalRawTensor **out_tensors,
                             int *out_count) {
    const char *p = pal_find_key(header, hend, "tensors");
    if (!p || p >= hend || *p != '[') {
        pal_errorf("header has no tensors array");
        return -1;
    }
    p++;
    PalRawTensor *tensors = NULL;
    int count = 0;
    int cap = 0;
    size_t expected_offset = 0;
    for (;;) {
        p = pal_skip_ws(p, hend);
        if (p >= hend) {
            pal_errorf("unterminated tensors array");
            goto fail;
        }
        if (*p == ']') {
            p++;
            break;
        }
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '{') {
            pal_errorf("malformed tensor entry");
            goto fail;
        }
        const char *obj_start = p;
        const char *obj_end = pal_match_delim(p, hend, '{', '}');
        if (!obj_end) {
            pal_errorf("unterminated tensor object");
            goto fail;
        }
        const char *oe = obj_end + 1;
        if (count == cap) {
            int new_cap = cap ? cap * 2 : 32;
            PalRawTensor *grown =
                (PalRawTensor *)realloc(tensors, (size_t)new_cap * sizeof(PalRawTensor));
            if (!grown) {
                pal_errorf("out of memory parsing tensor table");
                goto fail;
            }
            tensors = grown;
            cap = new_cap;
        }
        PalRawTensor *t = &tensors[count];
        memset(t, 0, sizeof(*t));

        const char *v = pal_find_key(obj_start, oe, "name");
        if (!v || pal_parse_string(v, oe, t->name, sizeof(t->name)) < 0) {
            pal_errorf("tensor entry has invalid name");
            goto fail;
        }
        v = pal_find_key(obj_start, oe, "dtype");
        if (!v || pal_parse_string(v, oe, t->dtype, sizeof(t->dtype)) < 0 ||
            strcmp(t->dtype, "float32") != 0) {
            pal_errorf("tensor %s is not float32", t->name);
            goto fail;
        }
        v = pal_find_key(obj_start, oe, "shape");
        if (!v || pal_parse_int_array(v, oe, t->dims, 4, &t->ndim) != 0) {
            pal_errorf("tensor %s has invalid shape", t->name);
            goto fail;
        }
        long long off = 0, nbytes = 0;
        if (pal_json_get_int(obj_start, oe, "offset", &off) != 0 || off < 0 ||
            pal_json_get_int(obj_start, oe, "nbytes", &nbytes) != 0 || nbytes < 0) {
            pal_errorf("tensor %s has invalid offset/nbytes", t->name);
            goto fail;
        }
        size_t elems = 1;
        for (int i = 0; i < t->ndim; i++) {
            if (elems > SIZE_MAX / (size_t)(t->dims[i] ? t->dims[i] : 1)) {
                pal_errorf("tensor %s shape overflows size_t", t->name);
                goto fail;
            }
            elems *= (size_t)t->dims[i];
        }
        if (elems > SIZE_MAX / sizeof(float) ||
            (uint64_t)elems * sizeof(float) != (uint64_t)nbytes) {
            pal_errorf("tensor %s nbytes does not match shape", t->name);
            goto fail;
        }
        if ((uint64_t)off > (uint64_t)SIZE_MAX || (size_t)off != expected_offset ||
            (uint64_t)nbytes > (uint64_t)payload_len ||
            expected_offset > payload_len - (size_t)nbytes) {
            pal_errorf("tensor %s is not contiguous in payload", t->name);
            goto fail;
        }
        t->offset = (size_t)off;
        t->nbytes = (size_t)nbytes;

        if (want_layer_slot) {
            long long layer = 0;
            if (pal_json_get_int(obj_start, oe, "layer", &layer) != 0 || layer < 0 ||
                layer > INT_MAX) {
                pal_errorf("state tensor %s has invalid layer", t->name);
                goto fail;
            }
            t->layer = (int)layer;
            v = pal_find_key(obj_start, oe, "slot");
            if (!v || pal_parse_string(v, oe, t->slot, sizeof(t->slot)) < 0) {
                pal_errorf("state tensor %s has invalid slot", t->name);
                goto fail;
            }
        }
        expected_offset += (size_t)nbytes;
        count++;
        p = obj_end + 1;
    }
    if (expected_offset != payload_len) {
        pal_errorf("tensor table accounts for %zu payload bytes, file has %zu",
                   expected_offset, payload_len);
        goto fail;
    }
    *out_tensors = tensors;
    *out_count = count;
    return 0;

fail:
    pal_free_raws(tensors);
    return -1;
}

/* ------------------------------------------------------------------------- */
/* Model                                                                     */
/* ------------------------------------------------------------------------- */

typedef struct {
    float *ln1_w;
    float *ln1_b;
    float *ln2_w;
    float *ln2_b;
    float *q_w;
    float *k_w;
    float *v_w;
    float *o_w;
    float *g_w;
    float *g_b;
    float *w_w;
    float *w_b;
    float *fc1_w;
    float *fc1_b;
    float *fc2_w;
    float *fc2_b;
} PalLayer;

struct PalModel {
    int vocab_size;
    int d_model;
    int n_layer;
    int n_head;
    int head_dim;
    int d_ff;
    int use_write_selector;
    int hard_write_selector;
    int use_position_embeddings;
    int max_position_embeddings;
    int tie_word_embeddings;
    int act_gelu;
    float layer_norm_eps;

    float *embed;
    float *pos_embed;
    float *sel_w;
    float *sel_b;
    float *lnf_w;
    float *lnf_b;
    float *lm_head;
    PalLayer *layers;
    float *storage;
    size_t n_params;
};

static PalRawTensor *pal_raw_find(PalRawTensor *tensors, int count, const char *name) {
    for (int i = 0; i < count; i++) {
        if (strcmp(tensors[i].name, name) == 0) return &tensors[i];
    }
    return NULL;
}

/* Look up a tensor and check its rank/dimensions.  Unused dims are -1. */
static float *pal_expect_tensor(PalRawTensor *tensors, int count, const char *name,
                                int ndim, int d0, int d1, int d2, int d3) {
    PalRawTensor *t = pal_raw_find(tensors, count, name);
    if (!t) {
        pal_errorf("model is missing tensor %s", name);
        return NULL;
    }
    int expected[4] = {d0, d1, d2, d3};
    if (t->ndim != ndim) {
        pal_errorf("tensor %s has rank %d, expected %d", name, t->ndim, ndim);
        return NULL;
    }
    for (int i = 0; i < ndim; i++) {
        if (expected[i] >= 0 && t->dims[i] != expected[i]) {
            pal_errorf("tensor %s has dimension %d = %d, expected %d", name, i,
                       t->dims[i], expected[i]);
            return NULL;
        }
    }
    return t->data;
}

static int pal_positive_int(const char *header, const char *hend, const char *key,
                            int *out) {
    long long v = 0;
    if (pal_json_get_int(header, hend, key, &v) != 0 || v <= 0 || v > INT_MAX) {
        pal_errorf("model header has invalid %s", key);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int pal_bool_int(const char *header, const char *hend, const char *key,
                        int *out) {
    long long v = 0;
    if (pal_json_get_int(header, hend, key, &v) != 0 || (v != 0 && v != 1)) {
        pal_errorf("model header has invalid %s", key);
        return -1;
    }
    *out = (int)v;
    return 0;
}

void pal_model_free(PalModel *model) {
    if (!model) return;
    free(model->layers);
    free(model->storage);
    free(model);
}

int pal_model_vocab_size(const PalModel *model) {
    return model ? model->vocab_size : 0;
}
int pal_model_d_model(const PalModel *model) {
    return model ? model->d_model : 0;
}
int pal_model_n_layer(const PalModel *model) {
    return model ? model->n_layer : 0;
}
int pal_model_n_head(const PalModel *model) {
    return model ? model->n_head : 0;
}
int pal_model_d_ff(const PalModel *model) {
    return model ? model->d_ff : 0;
}
size_t pal_model_param_count(const PalModel *model) {
    return model ? model->n_params : 0;
}
size_t pal_model_state_bytes(const PalModel *model) {
    if (!model) return 0;
    size_t h = (size_t)model->head_dim;
    size_t per_head = h * h + h;
    return (size_t)model->n_layer * (size_t)model->n_head * per_head * sizeof(float);
}

PalModel *pal_model_load(const char *path) {
    pal_clear_error();
    if (!path) {
        pal_errorf("model path is NULL");
        return NULL;
    }
    if (!pal_host_is_little()) {
        pal_errorf("portable format v1 requires a little-endian host");
        return NULL;
    }
    unsigned char *file = NULL;
    size_t file_len = 0;
    if (pal_read_file(path, &file, &file_len) != 0) return NULL;
    if (file_len < PAL_HEADER_SIZE) {
        pal_errorf("model file %s is truncated", path);
        free(file);
        return NULL;
    }
    if (memcmp(file, PAL_MODEL_MAGIC, 8) != 0) {
        pal_errorf("not a PALMDL1 model file (bad magic): %s", path);
        free(file);
        return NULL;
    }
    uint32_t header_len = pal_u32le(file + 8);
    uint64_t payload_len64 = pal_u64le(file + 12);
    uint32_t expected_crc = pal_u32le(file + 20);
    if (header_len == 0 || payload_len64 > (uint64_t)SIZE_MAX) {
        pal_errorf("invalid model header lengths");
        free(file);
        return NULL;
    }
    size_t payload_len = (size_t)payload_len64;
    if ((size_t)header_len > file_len - PAL_HEADER_SIZE ||
        payload_len != file_len - PAL_HEADER_SIZE - (size_t)header_len) {
        pal_errorf("model file length does not match header");
        free(file);
        return NULL;
    }
    const unsigned char *header_bytes = file + PAL_HEADER_SIZE;
    const unsigned char *payload_bytes = header_bytes + header_len;
    uint32_t crc = pal_crc32(header_bytes, header_len, 0);
    crc = pal_crc32(payload_bytes, payload_len, crc);
    if (crc != expected_crc) {
        pal_errorf("model checksum mismatch: expected %08x, got %08x", expected_crc, crc);
        free(file);
        return NULL;
    }
    char *header = (char *)malloc((size_t)header_len + 1);
    if (!header) {
        pal_errorf("out of memory reading model header");
        free(file);
        return NULL;
    }
    memcpy(header, header_bytes, header_len);
    header[header_len] = '\0';
    const char *hend = header + header_len;

    PalModel *model = (PalModel *)calloc(1, sizeof(PalModel));
    if (!model) {
        pal_errorf("out of memory allocating model");
        free(header);
        free(file);
        return NULL;
    }
    if (pal_json_string_equals(header, hend, "format", "palimpsest-model") != 0 ||
        pal_json_string_equals(header, hend, "endian", "little") != 0 ||
        pal_json_string_equals(header, hend, "layout", "contiguous-row-major") != 0) {
        pal_errorf("unsupported model format/endian/layout");
        goto fail;
    }
    long long version = 0;
    if (pal_json_get_int(header, hend, "version", &version) != 0 || version != 1) {
        pal_errorf("unsupported model format version");
        goto fail;
    }
    if (pal_json_string_equals(header, hend, "rule", "hebbian") != 0) {
        pal_errorf("native runtime v1 supports rule=hebbian only");
        goto fail;
    }
    if (pal_json_string_equals(header, hend, "hidden_act", "gelu") == 0) {
        model->act_gelu = 1;
    } else if (pal_json_string_equals(header, hend, "hidden_act", "relu") == 0) {
        model->act_gelu = 0;
    } else {
        pal_errorf("unsupported hidden_act (expected gelu or relu)");
        goto fail;
    }
    if (pal_positive_int(header, hend, "vocab_size", &model->vocab_size) != 0 ||
        pal_positive_int(header, hend, "d_model", &model->d_model) != 0 ||
        pal_positive_int(header, hend, "n_layer", &model->n_layer) != 0 ||
        pal_positive_int(header, hend, "n_head", &model->n_head) != 0 ||
        pal_positive_int(header, hend, "d_ff", &model->d_ff) != 0) {
        goto fail;
    }
    if (model->d_model % model->n_head != 0) {
        pal_errorf("d_model must be divisible by n_head");
        goto fail;
    }
    model->head_dim = model->d_model / model->n_head;
    if (pal_bool_int(header, hend, "use_write_selector", &model->use_write_selector) != 0 ||
        pal_bool_int(header, hend, "hard_write_selector", &model->hard_write_selector) != 0 ||
        pal_bool_int(header, hend, "use_position_embeddings",
                     &model->use_position_embeddings) != 0 ||
        pal_bool_int(header, hend, "tie_word_embeddings", &model->tie_word_embeddings) != 0) {
        goto fail;
    }
    if (pal_positive_int(header, hend, "max_position_embeddings",
                         &model->max_position_embeddings) != 0) {
        goto fail;
    }
    double eps = 0.0;
    if (pal_json_get_double(header, hend, "layer_norm_eps", &eps) != 0 || eps <= 0.0 ||
        eps > 1.0) {
        pal_errorf("model header has invalid layer_norm_eps");
        goto fail;
    }
    model->layer_norm_eps = (float)eps;

    PalRawTensor *tensors = NULL;
    int ntensors = 0;
    if (pal_parse_tensors(header, hend, payload_len, 0, &tensors, &ntensors) != 0) {
        goto fail;
    }
    if (payload_len % sizeof(float) != 0) {
        pal_errorf("model payload is not a whole number of float32 values");
        pal_free_raws(tensors);
        goto fail;
    }
    model->n_params = payload_len / sizeof(float);
    size_t alloc_bytes = payload_len ? payload_len : 4;
    model->storage = (float *)malloc(alloc_bytes);
    if (!model->storage) {
        pal_errorf("out of memory allocating model weights");
        pal_free_raws(tensors);
        goto fail;
    }
    memcpy(model->storage, payload_bytes, payload_len);
    for (int i = 0; i < ntensors; i++) {
        tensors[i].data = model->storage + tensors[i].offset / sizeof(float);
    }
    const int V = model->vocab_size, D = model->d_model;
    const int L = model->n_layer, H = model->n_head;
    const int FF = model->d_ff;
    if (!(model->embed = pal_expect_tensor(tensors, ntensors,
                                           "model.embed_tokens.weight", 2, V, D, -1, -1))) {
        pal_free_raws(tensors);
        goto fail;
    }
    if (model->use_position_embeddings) {
        if (!(model->pos_embed = pal_expect_tensor(
                  tensors, ntensors, "model.pos_embed.weight", 2,
                  model->max_position_embeddings, D, -1, -1))) {
            pal_free_raws(tensors);
            goto fail;
        }
    }
    if (model->use_write_selector) {
        if (!(model->sel_w = pal_expect_tensor(tensors, ntensors,
                                               "model.write_selector.weight", 2, H, D, -1, -1)) ||
            !(model->sel_b = pal_expect_tensor(tensors, ntensors,
                                               "model.write_selector.bias", 1, H, -1, -1, -1))) {
            pal_free_raws(tensors);
            goto fail;
        }
    }
    if (!(model->lnf_w = pal_expect_tensor(tensors, ntensors, "model.norm.weight", 1, D, -1, -1, -1)) ||
        !(model->lnf_b = pal_expect_tensor(tensors, ntensors, "model.norm.bias", 1, D, -1, -1, -1)) ||
        !(model->lm_head = pal_expect_tensor(tensors, ntensors, "lm_head.weight", 2, V, D, -1, -1))) {
        pal_free_raws(tensors);
        goto fail;
    }
    model->layers = (PalLayer *)calloc((size_t)L, sizeof(PalLayer));
    if (!model->layers) {
        pal_errorf("out of memory allocating layers");
        pal_free_raws(tensors);
        goto fail;
    }
    for (int i = 0; i < L; i++) {
        PalLayer *ly = &model->layers[i];
        char name[192];
#define PAL_LAYER2(field, suffix, expected0, expected1)                                      \
    do {                                                                                     \
        snprintf(name, sizeof(name), "model.layers.%d.%s", i, suffix);                       \
        if (!((field) = pal_expect_tensor(tensors, ntensors, name, 2, (expected0),           \
                                          (expected1), -1, -1))) {                           \
            pal_free_raws(tensors);                                                          \
            goto fail;                                                                       \
        }                                                                                    \
    } while (0)
#define PAL_LAYER1(field, suffix, expected0)                                                 \
    do {                                                                                     \
        snprintf(name, sizeof(name), "model.layers.%d.%s", i, suffix);                       \
        if (!((field) = pal_expect_tensor(tensors, ntensors, name, 1, (expected0), -1, -1,   \
                                          -1))) {                                            \
            pal_free_raws(tensors);                                                          \
            goto fail;                                                                       \
        }                                                                                    \
    } while (0)
        PAL_LAYER1(ly->ln1_w, "input_layernorm.weight", D);
        PAL_LAYER1(ly->ln1_b, "input_layernorm.bias", D);
        PAL_LAYER1(ly->ln2_w, "post_attention_layernorm.weight", D);
        PAL_LAYER1(ly->ln2_b, "post_attention_layernorm.bias", D);
        PAL_LAYER2(ly->q_w, "self_attn.q_proj.weight", D, D);
        PAL_LAYER2(ly->k_w, "self_attn.k_proj.weight", D, D);
        PAL_LAYER2(ly->v_w, "self_attn.v_proj.weight", D, D);
        PAL_LAYER2(ly->o_w, "self_attn.o_proj.weight", D, D);
        PAL_LAYER2(ly->g_w, "self_attn.g_proj.weight", H, D);
        PAL_LAYER1(ly->g_b, "self_attn.g_proj.bias", H);
        PAL_LAYER2(ly->w_w, "self_attn.w_proj.weight", H, D);
        PAL_LAYER1(ly->w_b, "self_attn.w_proj.bias", H);
        PAL_LAYER2(ly->fc1_w, "mlp.fc1.weight", FF, D);
        PAL_LAYER1(ly->fc1_b, "mlp.fc1.bias", FF);
        PAL_LAYER2(ly->fc2_w, "mlp.fc2.weight", D, FF);
        PAL_LAYER1(ly->fc2_b, "mlp.fc2.bias", D);
#undef PAL_LAYER1
#undef PAL_LAYER2
    }
    pal_free_raws(tensors);
    free(header);
    free(file);
    return model;

fail:
    free(model->layers);
    free(model->storage);
    free(model);
    free(header);
    free(file);
    return NULL;
}

/* ------------------------------------------------------------------------- */
/* State                                                                     */
/* ------------------------------------------------------------------------- */

struct PalState {
    const PalModel *model;
    long long position;
    int n_layer;
    int n_head;
    int head_dim;
    size_t layer_stride;
    float *state; /* per layer: S [H*dh*dh] then prev [H*dh] */
    size_t state_floats;
    float *scratch;
    float *h;
    float *xnorm;
    float *q;
    float *k;
    float *v;
    float *y;
    float *proj;
    float *hidden;
    float *sel;
    float *gvec;
    float *wvec;
};

void pal_state_free(PalState *state) {
    if (!state) return;
    free(state->state);
    free(state->scratch);
    free(state);
}

int pal_state_reset(PalState *state) {
    pal_clear_error();
    if (!state) {
        pal_errorf("state is NULL");
        return -1;
    }
    state->position = 0;
    memset(state->state, 0, state->state_floats * sizeof(float));
    return 0;
}

long long pal_state_position(const PalState *state) {
    return state ? state->position : 0;
}

size_t pal_state_memory_bytes(const PalState *state) {
    return state ? state->state_floats * sizeof(float) : 0;
}

PalState *pal_state_new(const PalModel *model) {
    pal_clear_error();
    if (!model) {
        pal_errorf("model is NULL");
        return NULL;
    }
    PalState *state = (PalState *)calloc(1, sizeof(PalState));
    if (!state) {
        pal_errorf("out of memory allocating state");
        return NULL;
    }
    state->model = model;
    state->n_layer = model->n_layer;
    state->n_head = model->n_head;
    state->head_dim = model->head_dim;
    size_t H = (size_t)model->n_head;
    size_t dh = (size_t)model->head_dim;
    size_t per_head = dh * dh + dh;
    size_t layer_floats = H * per_head;
    if (layer_floats > SIZE_MAX / (size_t)model->n_layer) {
        pal_errorf("state size overflows size_t");
        free(state);
        return NULL;
    }
    state->layer_stride = layer_floats;
    state->state_floats = (size_t)model->n_layer * layer_floats;
    state->state = (float *)calloc(state->state_floats, sizeof(float));
    if (!state->state) {
        pal_errorf("out of memory allocating recurrent state");
        free(state);
        return NULL;
    }
    size_t D = (size_t)model->d_model;
    size_t FF = (size_t)model->d_ff;
    size_t scratch_floats = 7 * D + FF + 3 * H;
    state->scratch = (float *)calloc(scratch_floats, sizeof(float));
    if (!state->scratch) {
        pal_errorf("out of memory allocating scratch buffers");
        pal_state_free(state);
        return NULL;
    }
    float *p = state->scratch;
    state->h = p; p += D;
    state->xnorm = p; p += D;
    state->q = p; p += D;
    state->k = p; p += D;
    state->v = p; p += D;
    state->y = p; p += D;
    state->proj = p; p += D;
    state->hidden = p; p += FF;
    state->sel = p; p += H;
    state->gvec = p; p += H;
    state->wvec = p;
    return state;
}

/* Simple growable string buffer for constructing canonical state headers. */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
    int failed;
} PalBuf;

static int pal_buf_reserve(PalBuf *b, size_t extra) {
    if (b->failed) return -1;
    if (extra > SIZE_MAX - b->len - 1) {
        b->failed = 1;
        return -1;
    }
    size_t need = b->len + extra + 1;
    if (need <= b->cap) return 0;
    size_t new_cap = b->cap ? b->cap : 512;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2) {
            new_cap = need;
            break;
        }
        new_cap *= 2;
    }
    char *grown = (char *)realloc(b->data, new_cap);
    if (!grown) {
        b->failed = 1;
        return -1;
    }
    b->data = grown;
    b->cap = new_cap;
    return 0;
}

static void pal_buf_printf(PalBuf *b, const char *fmt, ...) {
    if (b->failed) return;
    va_list ap;
    va_start(ap, fmt);
    va_list copy;
    va_copy(copy, ap);
    int n = vsnprintf(NULL, 0, fmt, copy);
    va_end(copy);
    if (n < 0) {
        b->failed = 1;
        va_end(ap);
        return;
    }
    if (pal_buf_reserve(b, (size_t)n) != 0) {
        va_end(ap);
        return;
    }
    vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap);
    b->len += (size_t)n;
    va_end(ap);
}

int pal_state_save(const PalModel *model, const PalState *state, const char *path) {
    pal_clear_error();
    if (!model || !state || !path) {
        pal_errorf("model, state and path are required");
        return -1;
    }
    if (!pal_host_is_little()) {
        pal_errorf("portable format v1 requires a little-endian host");
        return -1;
    }
    if (state->model != model || state->n_layer != model->n_layer ||
        state->n_head != model->n_head || state->head_dim != model->head_dim) {
        pal_errorf("state does not belong to this model");
        return -1;
    }
    size_t payload_len = pal_model_state_bytes(model);
    size_t H = (size_t)model->n_head;
    size_t dh = (size_t)model->head_dim;
    size_t s_floats = H * dh * dh;
    PalBuf b = {0};
    pal_buf_printf(&b,
                   "{\"batch_size\":1,\"endian\":\"little\","
                   "\"format\":\"palimpsest-state\","
                   "\"layout\":\"contiguous-row-major\",\"n_layers\":%d,"
                   "\"position_offset\":%lld,\"tensors\":[",
                   model->n_layer, state->position);
    size_t offset = 0;
    size_t entry = 0;
    for (int l = 0; l < model->n_layer && !b.failed; l++) {
        size_t s_bytes = s_floats * sizeof(float);
        size_t p_bytes = H * dh * sizeof(float);
        if (entry++) pal_buf_printf(&b, ",");
        pal_buf_printf(&b,
                       "{\"dtype\":\"float32\",\"layer\":%d,\"name\":\"layer%d.S\","
                       "\"nbytes\":%zu,\"offset\":%zu,\"shape\":[1,%d,%zu,%zu],"
                       "\"slot\":\"S\"}",
                       l, l, s_bytes, offset, model->n_head, dh, dh);
        offset += s_bytes;
        pal_buf_printf(&b, ",");
        pal_buf_printf(&b,
                       "{\"dtype\":\"float32\",\"layer\":%d,\"name\":\"layer%d.prev\","
                       "\"nbytes\":%zu,\"offset\":%zu,\"shape\":[1,%d,%zu],"
                       "\"slot\":\"prev\"}",
                       l, l, p_bytes, offset, model->n_head, dh);
        offset += p_bytes;
    }
    pal_buf_printf(&b, "],\"version\":1}");
    if (b.failed || b.len > UINT32_MAX || offset != payload_len) {
        pal_errorf("failed to build state header");
        free(b.data);
        return -1;
    }
    uint32_t crc = pal_crc32((const unsigned char *)b.data, b.len, 0);
    crc = pal_crc32((const unsigned char *)state->state, payload_len, crc);

    FILE *f = fopen(path, "wb");
    if (!f) {
        pal_errorf("cannot open %s for writing: %s", path, strerror(errno));
        free(b.data);
        return -1;
    }
    unsigned char fixed[PAL_HEADER_SIZE];
    memcpy(fixed, PAL_STATE_MAGIC, 8);
    pal_write_u32le(fixed + 8, (uint32_t)b.len);
    pal_write_u64le(fixed + 12, (uint64_t)payload_len);
    pal_write_u32le(fixed + 20, crc);
    int ok = pal_write_all(f, fixed, PAL_HEADER_SIZE) &&
             pal_write_all(f, b.data, b.len) &&
             pal_write_all(f, state->state, payload_len);
    if (fclose(f) != 0) ok = 0;
    free(b.data);
    if (!ok) {
        pal_errorf("failed writing state file %s", path);
        remove(path);
        return -1;
    }
    return 0;
}

PalState *pal_state_load(const PalModel *model, const char *path) {
    pal_clear_error();
    if (!model || !path) {
        pal_errorf("model and path are required");
        return NULL;
    }
    if (!pal_host_is_little()) {
        pal_errorf("portable format v1 requires a little-endian host");
        return NULL;
    }
    unsigned char *file = NULL;
    size_t file_len = 0;
    if (pal_read_file(path, &file, &file_len) != 0) return NULL;
    if (file_len < PAL_HEADER_SIZE) {
        pal_errorf("state file is truncated");
        free(file);
        return NULL;
    }
    if (memcmp(file, PAL_STATE_MAGIC, 8) != 0) {
        pal_errorf("not a PALSTS1 state file (bad magic)");
        free(file);
        return NULL;
    }
    uint32_t header_len = pal_u32le(file + 8);
    uint64_t payload_len64 = pal_u64le(file + 12);
    uint32_t expected_crc = pal_u32le(file + 20);
    if (header_len == 0 || payload_len64 > (uint64_t)SIZE_MAX) {
        pal_errorf("invalid state header lengths");
        free(file);
        return NULL;
    }
    size_t payload_len = (size_t)payload_len64;
    if ((size_t)header_len > file_len - PAL_HEADER_SIZE ||
        payload_len != file_len - PAL_HEADER_SIZE - (size_t)header_len) {
        pal_errorf("state file length does not match header");
        free(file);
        return NULL;
    }
    const unsigned char *header_bytes = file + PAL_HEADER_SIZE;
    const unsigned char *payload_bytes = header_bytes + header_len;
    uint32_t crc = pal_crc32(header_bytes, header_len, 0);
    crc = pal_crc32(payload_bytes, payload_len, crc);
    if (crc != expected_crc) {
        pal_errorf("state checksum mismatch: expected %08x, got %08x", expected_crc, crc);
        free(file);
        return NULL;
    }
    char *header = (char *)malloc((size_t)header_len + 1);
    if (!header) {
        pal_errorf("out of memory reading state header");
        free(file);
        return NULL;
    }
    memcpy(header, header_bytes, header_len);
    header[header_len] = '\0';
    const char *hend = header + header_len;
    if (pal_json_string_equals(header, hend, "format", "palimpsest-state") != 0 ||
        pal_json_string_equals(header, hend, "endian", "little") != 0 ||
        pal_json_string_equals(header, hend, "layout", "contiguous-row-major") != 0) {
        pal_errorf("unsupported state format/endian/layout");
        free(header);
        free(file);
        return NULL;
    }
    long long version = 0, batch = 0, n_layers = 0, position = 0;
    if (pal_json_get_int(header, hend, "version", &version) != 0 || version != 1) {
        pal_errorf("unsupported state format version");
        free(header);
        free(file);
        return NULL;
    }
    if (pal_json_get_int(header, hend, "batch_size", &batch) != 0 || batch != 1) {
        pal_errorf("native runtime v1 supports batch_size=1 states only");
        free(header);
        free(file);
        return NULL;
    }
    if (pal_json_get_int(header, hend, "n_layers", &n_layers) != 0 ||
        n_layers != model->n_layer) {
        pal_errorf("state n_layers does not match model");
        free(header);
        free(file);
        return NULL;
    }
    if (pal_json_get_int(header, hend, "position_offset", &position) != 0 ||
        position < 0) {
        pal_errorf("state position_offset is invalid");
        free(header);
        free(file);
        return NULL;
    }
    if (model->use_position_embeddings && position > model->max_position_embeddings) {
        pal_errorf("state position_offset exceeds max_position_embeddings");
        free(header);
        free(file);
        return NULL;
    }
    if (payload_len != pal_model_state_bytes(model)) {
        pal_errorf("state payload size does not match model geometry");
        free(header);
        free(file);
        return NULL;
    }
    PalRawTensor *tensors = NULL;
    int ntensors = 0;
    if (pal_parse_tensors(header, hend, payload_len, 1, &tensors, &ntensors) != 0) {
        free(header);
        free(file);
        return NULL;
    }
    PalState *state = pal_state_new(model);
    if (!state) {
        pal_free_raws(tensors);
        free(header);
        free(file);
        return NULL;
    }
    int *seen_s = (int *)calloc((size_t)model->n_layer, sizeof(int));
    int *seen_p = (int *)calloc((size_t)model->n_layer, sizeof(int));
    if (!seen_s || !seen_p) {
        pal_errorf("out of memory validating state");
        free(seen_s);
        free(seen_p);
        pal_state_free(state);
        pal_free_raws(tensors);
        free(header);
        free(file);
        return NULL;
    }
    int H = model->n_head;
    int dh = model->head_dim;
    size_t s_floats = (size_t)H * (size_t)dh * (size_t)dh;
    size_t s_bytes = s_floats * sizeof(float);
    size_t p_floats = (size_t)H * (size_t)dh;
    size_t p_bytes = p_floats * sizeof(float);
    int ok = 1;
    for (int i = 0; i < ntensors && ok; i++) {
        PalRawTensor *t = &tensors[i];
        int l = t->layer;
        if (l < 0 || l >= model->n_layer) {
            pal_errorf("state tensor %s has layer out of range", t->name);
            ok = 0;
            break;
        }
        int is_s = strcmp(t->slot, "S") == 0;
        int is_p = strcmp(t->slot, "prev") == 0;
        if (!is_s && !is_p) {
            pal_errorf("state tensor %s has invalid slot", t->name);
            ok = 0;
            break;
        }
        if (is_s) {
            if (seen_s[l] || t->ndim != 4 || t->dims[0] != 1 || t->dims[1] != H ||
                t->dims[2] != dh || t->dims[3] != dh || t->nbytes != s_bytes) {
                pal_errorf("state tensor %s has wrong shape/duplicate slot", t->name);
                ok = 0;
                break;
            }
            seen_s[l] = 1;
            float *dst = state->state + (size_t)l * state->layer_stride;
            memcpy(dst, payload_bytes + t->offset, s_bytes);
        } else {
            if (seen_p[l] || t->ndim != 3 || t->dims[0] != 1 || t->dims[1] != H ||
                t->dims[2] != dh || t->nbytes != p_bytes) {
                pal_errorf("state tensor %s has wrong shape/duplicate slot", t->name);
                ok = 0;
                break;
            }
            seen_p[l] = 1;
            float *dst = state->state + (size_t)l * state->layer_stride + s_floats;
            memcpy(dst, payload_bytes + t->offset, p_bytes);
        }
    }
    if (ok) {
        for (int l = 0; l < model->n_layer; l++) {
            if (!seen_s[l] || !seen_p[l]) {
                pal_errorf("state is missing S or prev for layer %d", l);
                ok = 0;
                break;
            }
        }
    }
    free(seen_s);
    free(seen_p);
    pal_free_raws(tensors);
    free(header);
    free(file);
    if (!ok) {
        pal_state_free(state);
        return NULL;
    }
    state->position = position;
    return state;
}

/* ------------------------------------------------------------------------- */
/* Inference                                                                 */
/* ------------------------------------------------------------------------- */

static inline float pal_sigmoid(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

static void pal_layernorm(const float *x, const float *w, const float *b, float *y,
                          int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)x[i];
    float mean = (float)(sum / (double)n);
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)x[i] - (double)mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf((float)(var / (double)n) + eps);
    for (int i = 0; i < n; i++) {
        y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/* y[o] = (W @ x)[o] + (b ? b[o] : 0), W is row-major [out_dim, in_dim]. */
static void pal_matvec(const float *W, const float *x, const float *b, float *y,
                       int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; o++) {
        const float *row = W + (size_t)o * (size_t)in_dim;
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < in_dim; i++) acc += row[i] * x[i];
        y[o] = acc;
    }
}

static void pal_activate(float *x, int n, int is_gelu) {
    if (is_gelu) {
        const float inv_sqrt2 = 0.70710678118654752440f;
        for (int i = 0; i < n; i++) {
            float v = x[i];
            x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        }
    } else {
        for (int i = 0; i < n; i++) {
            if (x[i] < 0.0f) x[i] = 0.0f;
        }
    }
}

int pal_argmax(const float *logits, int n) {
    if (!logits || n <= 0) return -1;
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

int pal_step(const PalModel *model, PalState *state, int token, float *logits) {
    pal_clear_error();
    if (!model || !state || !logits) {
        pal_errorf("model, state and logits are required");
        return -1;
    }
    if (state->model != model || state->n_layer != model->n_layer ||
        state->n_head != model->n_head || state->head_dim != model->head_dim) {
        pal_errorf("state does not belong to this model");
        return -1;
    }
    if (token < 0 || token >= model->vocab_size) {
        pal_errorf("token id %d is outside 0..%d", token, model->vocab_size - 1);
        return -1;
    }
    if (model->use_position_embeddings &&
        state->position >= (long long)model->max_position_embeddings) {
        pal_errorf("position exceeds max_position_embeddings");
        return -1;
    }
    const int D = model->d_model;
    const int H = model->n_head;
    const int dh = model->head_dim;
    const int FF = model->d_ff;
    const float eps = model->layer_norm_eps;

    float *h = state->h;
    float *xnorm = state->xnorm;
    float *q = state->q;
    float *k = state->k;
    float *v = state->v;
    float *y = state->y;
    float *proj = state->proj;
    float *hidden = state->hidden;
    float *sel = state->sel;
    float *gvec = state->gvec;
    float *wvec = state->wvec;

    memcpy(h, model->embed + (size_t)token * (size_t)D, (size_t)D * sizeof(float));

    /* The selector sees the raw token embedding (before position addition), as
     * in PalimpsestModel.forward/stream. */
    if (model->use_write_selector) {
        for (int j = 0; j < H; j++) {
            const float *row = model->sel_w + (size_t)j * (size_t)D;
            float acc = model->sel_b[j];
            for (int i = 0; i < D; i++) acc += row[i] * h[i];
            float s = pal_sigmoid(acc);
            if (model->hard_write_selector) s = s > 0.5f ? 1.0f : 0.0f;
            sel[j] = s;
        }
    }
    if (model->use_position_embeddings) {
        const float *pe = model->pos_embed + (size_t)state->position * (size_t)D;
        for (int i = 0; i < D; i++) h[i] += pe[i];
    }

    for (int l = 0; l < model->n_layer; l++) {
        const PalLayer *ly = &model->layers[l];
        float *base = state->state + (size_t)l * state->layer_stride;
        float *S = base;
        float *prev = base + (size_t)H * (size_t)dh * (size_t)dh;

        pal_layernorm(h, ly->ln1_w, ly->ln1_b, xnorm, D, eps);
        pal_matvec(ly->q_w, xnorm, NULL, q, D, D);
        pal_matvec(ly->k_w, xnorm, NULL, k, D, D);
        pal_matvec(ly->v_w, xnorm, NULL, v, D, D);
        for (int j = 0; j < H; j++) {
            const float *row = ly->g_w + (size_t)j * (size_t)D;
            float acc = ly->g_b[j];
            for (int i = 0; i < D; i++) acc += row[i] * xnorm[i];
            gvec[j] = pal_sigmoid(acc);
            row = ly->w_w + (size_t)j * (size_t)D;
            acc = ly->w_b[j];
            for (int i = 0; i < D; i++) acc += row[i] * xnorm[i];
            float wv = pal_sigmoid(acc);
            if (model->use_write_selector) wv *= sel[j];
            wvec[j] = wv;
        }
        for (int j = 0; j < H; j++) {
            const float *qj = q + (size_t)j * (size_t)dh;
            const float *kj = k + (size_t)j * (size_t)dh;
            const float *vj = v + (size_t)j * (size_t)dh;
            float *yj = y + (size_t)j * (size_t)dh;
            float *Sj = S + (size_t)j * (size_t)dh * (size_t)dh;
            float *pj = prev + (size_t)j * (size_t)dh;
            float g = gvec[j];
            float wv = wvec[j];
            float qkprev = 0.0f;
            for (int d = 0; d < dh; d++) qkprev += qj[d] * pj[d];
            float intra = wv * qkprev;
            for (int d = 0; d < dh; d++) {
                const float *row = Sj + (size_t)d * (size_t)dh;
                float dot = 0.0f;
                for (int e = 0; e < dh; e++) dot += row[e] * qj[e];
                yj[d] = g * dot + intra * vj[d];
            }
            for (int d = 0; d < dh; d++) {
                float *row = Sj + (size_t)d * (size_t)dh;
                float coeff = wv * vj[d];
                for (int e = 0; e < dh; e++) row[e] = g * row[e] + coeff * pj[e];
            }
            memcpy(pj, kj, (size_t)dh * sizeof(float));
        }
        pal_matvec(ly->o_w, y, NULL, proj, D, D);
        for (int i = 0; i < D; i++) h[i] += proj[i];

        pal_layernorm(h, ly->ln2_w, ly->ln2_b, xnorm, D, eps);
        pal_matvec(ly->fc1_w, xnorm, ly->fc1_b, hidden, FF, D);
        pal_activate(hidden, FF, model->act_gelu);
        pal_matvec(ly->fc2_w, hidden, ly->fc2_b, proj, D, FF);
        for (int i = 0; i < D; i++) h[i] += proj[i];
    }
    pal_layernorm(h, model->lnf_w, model->lnf_b, xnorm, D, eps);
    pal_matvec(model->lm_head, xnorm, NULL, logits, model->vocab_size, D);
    state->position++;
    return 0;
}
