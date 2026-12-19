/*
 * Palimpsest native CPU runtime (PALMDL1 v1, batch size 1).
 *
 * A single self-contained C11 translation unit: JSON-in-header binary parsing
 * for PALMDL1 models and PALSTS1 streaming state, CRC32 validation, and the
 * exact per-token fast-weight recurrences used by the PyTorch streaming path:
 *
 *   Hebbian:
 *     y_h = g_h * (S_h q_h) + w_h * (q_h . prev_h) * v_h
 *     S_h <- g_h * S_h + w_h * (v_h outer prev_h)
 *     prev_h <- k_h
 *   Delta / gated-delta (a = 1 or g_h, keys normalized per head):
 *     S <- a * S; err = v - S prev; S <- S + w (err outer prev)
 *     y = S q; prev <- normalized current key
 *
 * Weight matrices may be fp32 or symmetric per-row int8 with fp32 scales.
 * Matrix-vector kernels are scalar, AVX2 (-mavx2 on x86-64) or NEON
 * (AArch64/ARMv8); NEON dot-product instructions are runtime-gated on
 * HWCAP2_ASIMDDP.  Optional worker-pool row parallelism and int8 compute
 * modes (exact / dequant / fast) are opt-in and default to one thread and
 * exact fp32-equivalent math, so default outputs are unchanged.
 *
 * No Python, PyTorch, or third-party libraries are required, so the same
 * file builds on desktop CPUs and with an Android NDK / Termux clang.
 * Without -mavx2 or an ARM target it builds as a portable scalar kernel;
 * see docs/NATIVE_RUNTIME.md for measured parity, timing and limits.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1
#endif
#include "palimpsest.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define PAL_HAVE_THREADS 1
#define PAL_HAVE_PTHREADS 0
#elif defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#define PAL_HAVE_THREADS 1
#define PAL_HAVE_PTHREADS 1
#else
#define PAL_HAVE_THREADS 0
#define PAL_HAVE_PTHREADS 0
#endif

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
#include <sys/auxv.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define PAL_HAVE_AVX2 1
#else
#define PAL_HAVE_AVX2 0
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PAL_HAVE_NEON 1
#else
#define PAL_HAVE_NEON 0
#endif

#define PAL_MODEL_MAGIC "PALMDL1\n"
#define PAL_STATE_MAGIC "PALSTS1\n"
#define PAL_HEADER_SIZE 24u

enum {
    PAL_RULE_HEBBIAN = 0,
    PAL_RULE_DELTA = 1,
    PAL_RULE_GATED_DELTA = 2
};

enum { PAL_TENSOR_F32 = 0, PAL_TENSOR_I8 = 1 };

typedef struct {
    int rows;
    int cols;
    int quantized;
    int qmode;          /* PAL_QUANT_* for int8 matrices */
    const float *f;
    const int8_t *q;
    const float *scale;
    const float *deq;   /* widened fp32 copy (PAL_QUANT_DEQUANT) */
} PalMatrix;

static char g_last_error[512];

const char *pal_simd_name(void) {
#if PAL_HAVE_AVX2
    return "avx2";
#elif PAL_HAVE_NEON
    return "neon";
#else
    return "scalar";
#endif
}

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
    int dtype_code;
    char scales[192];
    int ndim;
    int dims[4];
    size_t offset;
    size_t nbytes;
    int layer;
    char slot[8];
    float *f32;
    int8_t *q8;
    float *scales_ptr;
    int is_scale_helper;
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
        if (!v || pal_parse_string(v, oe, t->dtype, sizeof(t->dtype)) < 0) {
            pal_errorf("tensor %s has invalid dtype", t->name);
            goto fail;
        }
        if (strcmp(t->dtype, "float32") == 0) {
            t->dtype_code = PAL_TENSOR_F32;
        } else if (strcmp(t->dtype, "int8") == 0) {
            t->dtype_code = PAL_TENSOR_I8;
        } else {
            pal_errorf("tensor %s has unsupported dtype %s", t->name, t->dtype);
            goto fail;
        }
        v = pal_find_key(obj_start, oe, "scales");
        if (v) {
            if (pal_parse_string(v, oe, t->scales, sizeof(t->scales)) < 0) {
                pal_errorf("tensor %s has invalid scales reference", t->name);
                goto fail;
            }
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
        if (t->dtype_code == PAL_TENSOR_F32) {
            if (elems > SIZE_MAX / sizeof(float) ||
                (uint64_t)elems * sizeof(float) != (uint64_t)nbytes) {
                pal_errorf("tensor %s nbytes does not match shape", t->name);
                goto fail;
            }
        } else if ((uint64_t)elems != (uint64_t)nbytes) {
            pal_errorf("int8 tensor %s nbytes does not match shape", t->name);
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
    PalMatrix q_w;
    PalMatrix k_w;
    PalMatrix v_w;
    PalMatrix o_w;
    PalMatrix g_w;
    float *g_b;
    PalMatrix w_w;
    float *w_b;
    PalMatrix fc1_w;
    float *fc1_b;
    PalMatrix fc2_w;
    float *fc2_b;
} PalLayer;

struct PalModel {
    int vocab_size;
    int d_model;
    int n_layer;
    int n_head;
    int head_dim;
    int d_ff;
    int rule;
    int byte_tokenizer;
    int quantized;
    int use_write_selector;
    int hard_write_selector;
    int use_position_embeddings;
    int max_position_embeddings;
    int tie_word_embeddings;
    int act_gelu;
    float layer_norm_eps;

    PalMatrix embed;
    PalMatrix pos_embed;
    PalMatrix sel_w;
    float *sel_b;
    float *lnf_w;
    float *lnf_b;
    PalMatrix lm_head;
    PalLayer *layers;
    float *fstorage;
    int8_t *qstorage;
    size_t fstorage_floats;
    size_t qstorage_bytes;
    int quant_mode;
    float *deqstorage;
    size_t deqstorage_floats;
    size_t n_params;
};

static void pal_model_apply_env_mode(PalModel *model);

static PalRawTensor *pal_raw_find(PalRawTensor *tensors, int count, const char *name) {
    for (int i = 0; i < count; i++) {
        if (strcmp(tensors[i].name, name) == 0) return &tensors[i];
    }
    return NULL;
}

/* Look up a float32 non-matrix tensor and check rank/dimensions.  Unused dims are -1. */
static float *pal_expect_vector(PalRawTensor *tensors, int count, const char *name,
                                int ndim, int d0, int d1, int d2, int d3) {
    PalRawTensor *t = pal_raw_find(tensors, count, name);
    if (!t) {
        pal_errorf("model is missing tensor %s", name);
        return NULL;
    }
    if (t->dtype_code != PAL_TENSOR_F32) {
        pal_errorf("tensor %s must be float32", name);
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
    return t->f32;
}

/* Look up a 2-D weight matrix, which may be float32 or per-row int8. */
static int pal_expect_matrix(PalRawTensor *tensors, int count, const char *name,
                             PalMatrix *out, int rows, int cols) {
    PalRawTensor *t = pal_raw_find(tensors, count, name);
    if (!t) {
        pal_errorf("model is missing matrix %s", name);
        return -1;
    }
    if (t->ndim != 2 || t->dims[0] != rows || t->dims[1] != cols) {
        pal_errorf("matrix %s has wrong shape", name);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->rows = rows;
    out->cols = cols;
    if (t->dtype_code == PAL_TENSOR_F32) {
        out->f = t->f32;
        out->quantized = 0;
    } else {
        if (!t->scales_ptr) {
            pal_errorf("int8 matrix %s has no scales tensor", name);
            return -1;
        }
        out->q = t->q8;
        out->scale = t->scales_ptr;
        out->quantized = 1;
    }
    return 0;
}

/* Copy parsed tensors out of the file payload into aligned storage. */
static int pal_materialize_model(PalModel *model, PalRawTensor *tensors, int ntensors,
                                 const unsigned char *payload, size_t payload_len) {
    size_t fcount = 0;
    size_t icount = 0;
    for (int i = 0; i < ntensors; i++) {
        PalRawTensor *t = &tensors[i];
        if (t->dtype_code == PAL_TENSOR_F32) {
            if (t->nbytes % sizeof(float) != 0) {
                pal_errorf("tensor %s size is not a multiple of float32", t->name);
                return -1;
            }
            fcount += t->nbytes / sizeof(float);
        } else {
            if (t->ndim != 2) {
                pal_errorf("int8 tensor %s must be a 2-D matrix", t->name);
                return -1;
            }
            icount += t->nbytes;
        }
    }
    model->fstorage = (float *)malloc((fcount ? fcount : 1) * sizeof(float));
    model->qstorage = (int8_t *)malloc(icount ? icount : 1);
    if (!model->fstorage || !model->qstorage) {
        pal_errorf("out of memory allocating model weights");
        return -1;
    }
    size_t foff = 0;
    size_t ioff = 0;
    for (int i = 0; i < ntensors; i++) {
        PalRawTensor *t = &tensors[i];
        if (t->dtype_code == PAL_TENSOR_F32) {
            size_t n = t->nbytes / sizeof(float);
            t->f32 = model->fstorage + foff;
            if (t->offset > payload_len || t->nbytes > payload_len - t->offset) {
                pal_errorf("tensor %s lies outside payload", t->name);
                return -1;
            }
            if (t->nbytes) memcpy(t->f32, payload + t->offset, t->nbytes);
            foff += n;
        } else {
            t->q8 = model->qstorage + ioff;
            if (t->offset > payload_len || t->nbytes > payload_len - t->offset) {
                pal_errorf("tensor %s lies outside payload", t->name);
                return -1;
            }
            if (t->nbytes) memcpy(t->q8, payload + t->offset, t->nbytes);
            ioff += t->nbytes;
        }
    }
    for (int i = 0; i < ntensors; i++) {
        PalRawTensor *t = &tensors[i];
        if (t->dtype_code != PAL_TENSOR_I8) continue;
        if (!t->scales[0]) {
            pal_errorf("int8 matrix %s is missing its scales reference", t->name);
            return -1;
        }
        PalRawTensor *st = pal_raw_find(tensors, ntensors, t->scales);
        if (!st || st->dtype_code != PAL_TENSOR_F32 || st->ndim != 1 ||
            st->dims[0] != t->dims[0] ||
            st->nbytes != (size_t)t->dims[0] * sizeof(float)) {
            pal_errorf("int8 matrix %s has an invalid scales tensor", t->name);
            return -1;
        }
        t->scales_ptr = st->f32;
        st->is_scale_helper = 1;
        model->quantized = 1;
    }
    size_t n_params = 0;
    for (int i = 0; i < ntensors; i++) {
        if (tensors[i].is_scale_helper) continue;
        size_t elems = 1;
        for (int d = 0; d < tensors[i].ndim; d++) elems *= (size_t)tensors[i].dims[d];
        n_params += elems;
    }
    model->n_params = n_params;
    model->fstorage_floats = fcount;
    model->qstorage_bytes = icount;
    return 0;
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
    free(model->fstorage);
    free(model->qstorage);
    free(model->deqstorage);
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
const char *pal_model_rule_name(const PalModel *model) {
    if (!model) return "unknown";
    if (model->rule == PAL_RULE_HEBBIAN) return "hebbian";
    if (model->rule == PAL_RULE_DELTA) return "delta";
    if (model->rule == PAL_RULE_GATED_DELTA) return "gated-delta";
    return "unknown";
}
const char *pal_model_tokenizer_name(const PalModel *model) {
    return model && model->byte_tokenizer ? "byte" : "ids";
}
int pal_model_quantized(const PalModel *model) {
    return model ? model->quantized : 0;
}

static PalModel *pal_model_parse(const unsigned char *file, size_t file_len) {
    if (!pal_host_is_little()) {
        pal_errorf("portable format v1 requires a little-endian host");
        return NULL;
    }
    if (file_len < PAL_HEADER_SIZE) {
        pal_errorf("model data is truncated");
        return NULL;
    }
    if (memcmp(file, PAL_MODEL_MAGIC, 8) != 0) {
        pal_errorf("not a PALMDL1 model (bad magic)");
        return NULL;
    }
    uint32_t header_len = pal_u32le(file + 8);
    uint64_t payload_len64 = pal_u64le(file + 12);
    uint32_t expected_crc = pal_u32le(file + 20);
    if (header_len == 0 || payload_len64 > (uint64_t)SIZE_MAX) {
        pal_errorf("invalid model header lengths");
        return NULL;
    }
    size_t payload_len = (size_t)payload_len64;
    if ((size_t)header_len > file_len - PAL_HEADER_SIZE ||
        payload_len != file_len - PAL_HEADER_SIZE - (size_t)header_len) {
        pal_errorf("model data length does not match header");
        return NULL;
    }
    const unsigned char *header_bytes = file + PAL_HEADER_SIZE;
    const unsigned char *payload_bytes = header_bytes + header_len;
    uint32_t crc = pal_crc32(header_bytes, header_len, 0);
    crc = pal_crc32(payload_bytes, payload_len, crc);
    if (crc != expected_crc) {
        pal_errorf("model checksum mismatch: expected %08x, got %08x", expected_crc, crc);
        return NULL;
    }
    char *header = (char *)malloc((size_t)header_len + 1);
    if (!header) {
        pal_errorf("out of memory reading model header");
        return NULL;
    }
    memcpy(header, header_bytes, header_len);
    header[header_len] = '\0';
    const char *hend = header + header_len;

    PalModel *model = (PalModel *)calloc(1, sizeof(PalModel));
    if (!model) {
        pal_errorf("out of memory allocating model");
        free(header);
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
    if (pal_json_string_equals(header, hend, "rule", "hebbian") == 0) {
        model->rule = PAL_RULE_HEBBIAN;
    } else if (pal_json_string_equals(header, hend, "rule", "delta") == 0) {
        model->rule = PAL_RULE_DELTA;
    } else if (pal_json_string_equals(header, hend, "rule", "gated-delta") == 0) {
        model->rule = PAL_RULE_GATED_DELTA;
    } else {
        pal_errorf("unsupported rule (expected hebbian, delta or gated-delta)");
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
    {
        const char *tokp = pal_find_key(header, hend, "tokenizer");
        if (tokp) {
            char tbuf[16];
            if (pal_parse_string(tokp, hend, tbuf, sizeof(tbuf)) < 0) {
                pal_errorf("model header has invalid tokenizer");
                goto fail;
            }
            if (strcmp(tbuf, "byte") == 0) {
                model->byte_tokenizer = 1;
            } else if (strcmp(tbuf, "ids") == 0) {
                model->byte_tokenizer = 0;
            } else {
                pal_errorf("unsupported tokenizer %s", tbuf);
                goto fail;
            }
        } else {
            model->byte_tokenizer = model->vocab_size == 256 ? 1 : 0;
        }
        if (model->byte_tokenizer && model->vocab_size < 256) {
            pal_errorf("byte tokenizer requires vocab_size >= 256");
            goto fail;
        }
    }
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
    if (pal_materialize_model(model, tensors, ntensors, payload_bytes, payload_len) != 0) {
        pal_free_raws(tensors);
        goto fail;
    }
    const int V = model->vocab_size, D = model->d_model;
    const int L = model->n_layer, H = model->n_head;
    const int FF = model->d_ff;
    if (pal_expect_matrix(tensors, ntensors, "model.embed_tokens.weight", &model->embed, V, D) != 0) {
        pal_free_raws(tensors);
        goto fail;
    }
    if (model->use_position_embeddings) {
        if (pal_expect_matrix(tensors, ntensors, "model.pos_embed.weight", &model->pos_embed,
                              model->max_position_embeddings, D) != 0) {
            pal_free_raws(tensors);
            goto fail;
        }
    }
    if (model->use_write_selector) {
        if (pal_expect_matrix(tensors, ntensors, "model.write_selector.weight",
                              &model->sel_w, H, D) != 0 ||
            !(model->sel_b = pal_expect_vector(tensors, ntensors,
                                               "model.write_selector.bias", 1, H, -1, -1, -1))) {
            pal_free_raws(tensors);
            goto fail;
        }
    }
    if (!(model->lnf_w = pal_expect_vector(tensors, ntensors, "model.norm.weight", 1, D, -1, -1, -1)) ||
        !(model->lnf_b = pal_expect_vector(tensors, ntensors, "model.norm.bias", 1, D, -1, -1, -1)) ||
        pal_expect_matrix(tensors, ntensors, "lm_head.weight", &model->lm_head, V, D) != 0) {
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
#define PAL_LAYERM(field, suffix, expected0, expected1)                                      \
    do {                                                                                     \
        snprintf(name, sizeof(name), "model.layers.%d.%s", i, suffix);                       \
        if (pal_expect_matrix(tensors, ntensors, name, &(field), (expected0),                \
                              (expected1)) != 0) {                                           \
            pal_free_raws(tensors);                                                          \
            goto fail;                                                                       \
        }                                                                                    \
    } while (0)
#define PAL_LAYER1(field, suffix, expected0)                                                 \
    do {                                                                                     \
        snprintf(name, sizeof(name), "model.layers.%d.%s", i, suffix);                       \
        if (!((field) = pal_expect_vector(tensors, ntensors, name, 1, (expected0), -1, -1,   \
                                          -1))) {                                            \
            pal_free_raws(tensors);                                                          \
            goto fail;                                                                       \
        }                                                                                    \
    } while (0)
        PAL_LAYER1(ly->ln1_w, "input_layernorm.weight", D);
        PAL_LAYER1(ly->ln1_b, "input_layernorm.bias", D);
        PAL_LAYER1(ly->ln2_w, "post_attention_layernorm.weight", D);
        PAL_LAYER1(ly->ln2_b, "post_attention_layernorm.bias", D);
        PAL_LAYERM(ly->q_w, "self_attn.q_proj.weight", D, D);
        PAL_LAYERM(ly->k_w, "self_attn.k_proj.weight", D, D);
        PAL_LAYERM(ly->v_w, "self_attn.v_proj.weight", D, D);
        PAL_LAYERM(ly->o_w, "self_attn.o_proj.weight", D, D);
        PAL_LAYERM(ly->g_w, "self_attn.g_proj.weight", H, D);
        PAL_LAYER1(ly->g_b, "self_attn.g_proj.bias", H);
        PAL_LAYERM(ly->w_w, "self_attn.w_proj.weight", H, D);
        PAL_LAYER1(ly->w_b, "self_attn.w_proj.bias", H);
        PAL_LAYERM(ly->fc1_w, "mlp.fc1.weight", FF, D);
        PAL_LAYER1(ly->fc1_b, "mlp.fc1.bias", FF);
        PAL_LAYERM(ly->fc2_w, "mlp.fc2.weight", D, FF);
        PAL_LAYER1(ly->fc2_b, "mlp.fc2.bias", D);
#undef PAL_LAYER1
#undef PAL_LAYERM
    }
    pal_free_raws(tensors);
    free(header);
    model->quant_mode = PAL_QUANT_EXACT;
    pal_model_apply_env_mode(model);
    return model;

fail:
    free(model->layers);
    free(model->fstorage);
    free(model->qstorage);
    free(model->deqstorage);
    free(model);
    free(header);
    return NULL;
}

PalModel *pal_model_load(const char *path) {
    pal_clear_error();
    if (!path) {
        pal_errorf("model path is NULL");
        return NULL;
    }
    unsigned char *file = NULL;
    size_t file_len = 0;
    if (pal_read_file(path, &file, &file_len) != 0) return NULL;
    PalModel *model = pal_model_parse(file, file_len);
    free(file);
    return model;
}

PalModel *pal_model_load_mem(const void *data, size_t len) {
    pal_clear_error();
    if (!data) {
        pal_errorf("model data is NULL");
        return NULL;
    }
    return pal_model_parse((const unsigned char *)data, len);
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
/* CPU features, worker pool and quantized compute modes                     */
/* ------------------------------------------------------------------------- */

static int g_cpu_features = -1;

#if defined(__aarch64__) && defined(__linux__)
/* Some vendor kernels omit AT_HWCAP2 from the aux vector even though the CPU
 * supports the dot-product extension; /proc/cpuinfo then still reports the
 * "asimddp" feature flag.  Parse that as a fallback so the runtime-gated
 * kernel can be used on those devices. */
static int pal_cpuinfo_has_asimddp(void) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    char line[512];
    int found = 0;
    while (!found && fgets(line, sizeof line, f)) {
        if (strncmp(line, "Features", 8) != 0) continue;
        const char *p = line;
        while ((p = strstr(p, "asimddp")) != NULL) {
            char before = (p == line) ? ' ' : p[-1];
            char after = p[7];
            if ((before == ' ' || before == '\t' || before == ':') &&
                (after == ' ' || after == '\t' || after == '\n' || after == '\0')) {
                found = 1;
                break;
            }
            p += 7;
        }
    }
    fclose(f);
    return found;
}
#endif

int pal_cpu_features(void) {
    if (g_cpu_features < 0) {
        int f = 0;
#if PAL_HAVE_AVX2
        /* AVX2 implies the 256-bit integer kernels (maddubs/psign/abs). */
        f = PAL_CPU_SIMD | PAL_CPU_DOTPROD;
#elif PAL_HAVE_NEON
        f = PAL_CPU_SIMD;
#if defined(__aarch64__) && defined(__linux__)
        /* HWCAP2_ASIMDDP (bit 1): AArch64 int8 dot product instructions.
         * Fall back to /proc/cpuinfo when the aux vector has no HWCAP2. */
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
        if ((hwcap2 & (1UL << 1)) || pal_cpuinfo_has_asimddp()) f |= PAL_CPU_DOTPROD;
#endif
#endif
        g_cpu_features = f;
    }
    return g_cpu_features;
}

const char *pal_kernel_name(void) {
#if PAL_HAVE_AVX2
    return "avx2";
#elif PAL_HAVE_NEON
    return (pal_cpu_features() & PAL_CPU_DOTPROD) ? "neon+dotprod" : "neon";
#else
    return "scalar";
#endif
}

/* ---- Worker pool -------------------------------------------------------- */

#define PAL_MAX_THREADS 16
/* Below this many multiply-adds a matvec stays on the calling thread. */
#define PAL_PARALLEL_MIN_WORK 8192

typedef void (*PalRangeFn)(void *ctx, int begin, int end);

static int g_threads = 0; /* 0 until resolved from PAL_THREADS / default 1 */

/* Spin hint for the hybrid worker pool.  Workers help on chunks when they
 * are scheduled; if a worker is parked or off-CPU the caller simply keeps
 * claiming chunks itself, so results never wait on a particular worker. */
#define PAL_POOL_SPIN_RELAX 100000u

static struct {
    int started;
    int nworkers;
    _Alignas(64) _Atomic int generation;
    _Alignas(64) _Atomic int active_gen;
    _Alignas(64) _Atomic int next_chunk;
    _Alignas(64) _Atomic int done_rows;
    _Alignas(64) _Atomic int quit;
    PalRangeFn fn;
    void *ctx;
    int total;
    int chunk;
#if defined(_WIN32)
    SRWLOCK mu;
    CONDITION_VARIABLE work_cv;
    HANDLE handles[PAL_MAX_THREADS];
#elif PAL_HAVE_PTHREADS
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_t threads[PAL_MAX_THREADS];
#endif
} g_pool
#if defined(_WIN32)
    = {.mu = SRWLOCK_INIT, .work_cv = CONDITION_VARIABLE_INIT, .handles = {0}}
#elif PAL_HAVE_PTHREADS
    = {.mu = PTHREAD_MUTEX_INITIALIZER, .work_cv = PTHREAD_COND_INITIALIZER,
       .threads = {0}}
#endif
    ;

#if PAL_HAVE_THREADS
/* One participation flag per worker, on separate cache lines. */
static _Alignas(64) _Atomic int g_pool_in_job[PAL_MAX_THREADS];
#endif

static inline void pal_cpu_relax(void) {
#if PAL_HAVE_AVX2
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_WIN32)
    YieldProcessor();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

/* CPUs this process may actually run on (affinity mask, not just online
 * CPUs).  Oversubscribing beyond this makes barriers wait for preempted
 * workers; Android confines apps to a subset of cores and some vendor
 * schedulers also hotplug cores dynamically. */
static int pal_available_cpus(void) {
    int c = 0;
#if defined(_WIN32)
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
        while (proc_mask) {
            proc_mask &= proc_mask - 1;
            c++;
        }
    }
    if (c < 1) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        c = (int)si.dwNumberOfProcessors;
    }
#elif PAL_HAVE_PTHREADS
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) c = CPU_COUNT(&set);
#endif
    if (c < 1) {
        long v = sysconf(_SC_NPROCESSORS_ONLN);
        if (v > 0) c = (int)v;
    }
#endif
    if (c < 1) c = 1;
    if (c > PAL_MAX_THREADS) c = PAL_MAX_THREADS;
    return c;
}

static int pal_auto_threads(void) {
    int c = pal_available_cpus();
    if (c > 8) c = 8;
    return c;
}

static int pal_clamp_threads(int n) {
    if (n < 1) n = 1;
    int c = pal_available_cpus();
    if (n > c) n = c;
    return n;
}

/* Default is 1 thread unless PAL_THREADS is set (0 = automatic). */
static int pal_threads_resolve(void) {
    if (g_threads > 0) return g_threads;
    int n = 1;
    const char *env = getenv("PAL_THREADS");
    if (env && *env) {
        int v = atoi(env);
        n = v <= 0 ? pal_auto_threads() : pal_clamp_threads(v);
    }
    g_threads = n;
    return n;
}

int pal_get_threads(void) { return pal_threads_resolve(); }

/* Sleeping workers wait on a condition variable (not a nanosleep poll: on
 * Android timer slack made polling stalls multi-millisecond).  Only the
 * notification path takes the mutex; chunk claiming/completion is atomic. */
#if defined(_WIN32)
static void pal_pool_lock(void) { AcquireSRWLockExclusive(&g_pool.mu); }
static void pal_pool_unlock(void) { ReleaseSRWLockExclusive(&g_pool.mu); }
static void pal_pool_wait_work(void) {
    SleepConditionVariableSRW(&g_pool.work_cv, &g_pool.mu, INFINITE, 0);
}
static void pal_pool_wake_workers(void) { WakeAllConditionVariable(&g_pool.work_cv); }
#elif PAL_HAVE_PTHREADS
static void pal_pool_lock(void) { pthread_mutex_lock(&g_pool.mu); }
static void pal_pool_unlock(void) { pthread_mutex_unlock(&g_pool.mu); }
static void pal_pool_wait_work(void) { pthread_cond_wait(&g_pool.work_cv, &g_pool.mu); }
static void pal_pool_wake_workers(void) { pthread_cond_broadcast(&g_pool.work_cv); }
#else
static void pal_pool_lock(void) {}
static void pal_pool_unlock(void) {}
static void pal_pool_wait_work(void) {}
static void pal_pool_wake_workers(void) {}
#endif

static void pal_pool_stop(void);

static
#if defined(_WIN32)
DWORD WINAPI
#else
void *
#endif
pal_pool_worker(void *arg) {
#if PAL_HAVE_THREADS
    int idx = (int)(intptr_t)arg - 1;
    int seen = 0;
    for (;;) {
        int gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
        if (gen == seen) {
            unsigned idle = 0;
            while (gen == seen) {
                if (atomic_load_explicit(&g_pool.quit, memory_order_acquire)) {
                    goto done;
                }
                if (idle < PAL_POOL_SPIN_RELAX) {
                    pal_cpu_relax();
                    idle++;
                    gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
                } else {
                    pal_pool_lock();
                    while (!atomic_load_explicit(&g_pool.quit, memory_order_acquire) &&
                           atomic_load_explicit(&g_pool.generation, memory_order_relaxed) == seen) {
                        pal_pool_wait_work();
                    }
                    int q = atomic_load_explicit(&g_pool.quit, memory_order_acquire);
                    pal_pool_unlock();
                    if (q) goto done;
                    gen = atomic_load_explicit(&g_pool.generation, memory_order_acquire);
                }
            }
        }
        if (atomic_load_explicit(&g_pool.quit, memory_order_acquire)) goto done;
        /* Try to help on this generation.  The store/load order against
         * active_gen and the dispatcher's close protocol ensures a worker
         * either sees the job open (and the dispatcher waits on this flag)
         * or sees it closed before touching fn/ctx.  No shared refcount. */
        atomic_store_explicit(&g_pool_in_job[idx], 1, memory_order_seq_cst);
        if (atomic_load_explicit(&g_pool.active_gen, memory_order_seq_cst) == gen) {
            PalRangeFn fn = g_pool.fn;
            void *ctx = g_pool.ctx;
            int total = g_pool.total;
            int chunk = g_pool.chunk;
            int b;
            while ((b = atomic_fetch_add_explicit(&g_pool.next_chunk, chunk,
                                                  memory_order_relaxed)) < total) {
                int e = b + chunk;
                if (e > total) e = total;
                if (fn) fn(ctx, b, e);
                atomic_fetch_add_explicit(&g_pool.done_rows, e - b, memory_order_release);
            }
        }
        atomic_store_explicit(&g_pool_in_job[idx], 0, memory_order_seq_cst);
        seen = gen;
    }
done:
    ;
#else
    (void)arg;
#endif
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

static void pal_pool_start(int nthreads) {
#if PAL_HAVE_THREADS
    if (g_pool.started) pal_pool_stop();
    pal_pool_lock();
    atomic_store_explicit(&g_pool.quit, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.generation, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.active_gen, 0, memory_order_relaxed);
    for (int i = 0; i < PAL_MAX_THREADS; i++) {
        atomic_store_explicit(&g_pool_in_job[i], 0, memory_order_relaxed);
    }
    g_pool.nworkers = 0;
    g_pool.started = 0;
    pal_pool_unlock();
    int want = nthreads - 1;
    if (want > PAL_MAX_THREADS - 1) want = PAL_MAX_THREADS - 1;
    if (want < 0) want = 0;
    int created = 0;
    for (int i = 0; i < want; i++) {
#if defined(_WIN32)
        HANDLE h = CreateThread(NULL, 0, pal_pool_worker,
                                (void *)(intptr_t)(i + 1), 0, NULL);
        if (!h) break;
        g_pool.handles[i] = h;
#else
        if (pthread_create(&g_pool.threads[i], NULL, pal_pool_worker,
                           (void *)(intptr_t)(i + 1)) != 0) {
            break;
        }
#endif
        created++;
    }
    pal_pool_lock();
    g_pool.nworkers = created;
    g_pool.started = 1;
    pal_pool_unlock();
#else
    (void)nthreads;
    g_pool.nworkers = 0;
    g_pool.started = 1;
#endif
}

static void pal_pool_stop(void) {
#if PAL_HAVE_THREADS
    if (!g_pool.started) return;
    pal_pool_lock();
    atomic_store_explicit(&g_pool.quit, 1, memory_order_release);
    pal_pool_wake_workers();
    pal_pool_unlock();
    for (int i = 0; i < g_pool.nworkers; i++) {
#if defined(_WIN32)
        WaitForSingleObject(g_pool.handles[i], INFINITE);
        CloseHandle(g_pool.handles[i]);
#else
        pthread_join(g_pool.threads[i], NULL);
#endif
    }
    pal_pool_lock();
    g_pool.nworkers = 0;
    g_pool.started = 0;
    atomic_store_explicit(&g_pool.quit, 0, memory_order_relaxed);
    pal_pool_unlock();
#endif
}

void pal_shutdown(void) { pal_pool_stop(); }

int pal_set_threads(int threads) {
    pal_clear_error();
    int n = threads <= 0 ? pal_auto_threads() : pal_clamp_threads(threads);
    if (g_pool.started) pal_pool_stop();
    g_threads = n;
    return n;
}

/* Run fn(ctx, range) across the caller plus any scheduled workers.  Rows are
 * handed out in small chunks; the caller also works and waits only for rows
 * already claimed, so a parked or preempted worker cannot stall the call. */
static void pal_parallel_for(int total, PalRangeFn fn, void *ctx) {
    if (total <= 0) return;
    int n = pal_threads_resolve();
#if PAL_HAVE_THREADS
    if (n > 1 && total >= 2) {
        if (!g_pool.started) pal_pool_start(n);
        int nworkers = g_pool.nworkers;
        if (nworkers > n - 1) nworkers = n - 1;
        if (nworkers > 0) {
            int threads = nworkers + 1;
            int bins = threads;
            int chunk = (total + bins - 1) / bins;
            if (chunk < 1) chunk = 1;
            pal_pool_lock();
            g_pool.fn = fn;
            g_pool.ctx = ctx;
            g_pool.total = total;
            g_pool.chunk = chunk;
            atomic_store_explicit(&g_pool.next_chunk, 0, memory_order_relaxed);
            atomic_store_explicit(&g_pool.done_rows, 0, memory_order_relaxed);
            int gen = atomic_load_explicit(&g_pool.generation, memory_order_relaxed) + 1;
            atomic_store_explicit(&g_pool.active_gen, gen, memory_order_seq_cst);
            atomic_store_explicit(&g_pool.generation, gen, memory_order_release);
            pal_pool_wake_workers();
            pal_pool_unlock();
            int b;
            while ((b = atomic_fetch_add_explicit(&g_pool.next_chunk, chunk,
                                                  memory_order_relaxed)) < total) {
                int e = b + chunk;
                if (e > total) e = total;
                fn(ctx, b, e);
                atomic_fetch_add_explicit(&g_pool.done_rows, e - b, memory_order_release);
            }
            while (atomic_load_explicit(&g_pool.done_rows, memory_order_acquire) < total) {
                pal_cpu_relax();
            }
            atomic_store_explicit(&g_pool.active_gen, 0, memory_order_seq_cst);
            for (;;) {
                int busy = 0;
                for (int i = 0; i < nworkers; i++) {
                    if (atomic_load_explicit(&g_pool_in_job[i], memory_order_seq_cst)) {
                        busy = 1;
                        break;
                    }
                }
                if (!busy) break;
                pal_cpu_relax();
            }
            return;
        }
    }
#else
    (void)n;
#endif
    fn(ctx, 0, total);
}

/* ---- Quantized compute modes -------------------------------------------- */

static void pal_model_matrices(PalModel *model, PalMatrix ***out_list, int *out_count) {
    int cap = 4 + 8 * (model->n_layer > 0 ? model->n_layer : 0);
    PalMatrix **list = (PalMatrix **)malloc((size_t)cap * sizeof(*list));
    if (!list) {
        *out_list = NULL;
        *out_count = 0;
        return;
    }
    int n = 0;
    list[n++] = &model->embed;
    list[n++] = &model->pos_embed;
    list[n++] = &model->sel_w;
    list[n++] = &model->lm_head;
    for (int l = 0; l < model->n_layer; l++) {
        PalLayer *ly = &model->layers[l];
        list[n++] = &ly->q_w;
        list[n++] = &ly->k_w;
        list[n++] = &ly->v_w;
        list[n++] = &ly->o_w;
        list[n++] = &ly->g_w;
        list[n++] = &ly->w_w;
        list[n++] = &ly->fc1_w;
        list[n++] = &ly->fc2_w;
    }
    *out_list = list;
    *out_count = n;
}

const char *pal_quant_mode_name(int mode) {
    switch (mode) {
        case PAL_QUANT_EXACT: return "exact";
        case PAL_QUANT_DEQUANT: return "dequant";
        case PAL_QUANT_FAST: return "fast";
        default: return "unknown";
    }
}

static int pal_dequantize_model(PalModel *model) {
    if (model->deqstorage) return 0;
    PalMatrix **list = NULL;
    int count = 0;
    pal_model_matrices(model, &list, &count);
    if (!list) {
        pal_errorf("out of memory listing matrices");
        return -1;
    }
    size_t elems = 0;
    for (int i = 0; i < count; i++) {
        PalMatrix *W = list[i];
        if (!W->quantized || W->rows <= 0 || W->cols <= 0) continue;
        if ((size_t)W->rows > SIZE_MAX / (size_t)W->cols - elems) {
            free(list);
            pal_errorf("model too large to dequantize");
            return -1;
        }
        elems += (size_t)W->rows * (size_t)W->cols;
    }
    float *buf = (float *)malloc((elems ? elems : 1) * sizeof(float));
    if (!buf) {
        free(list);
        pal_errorf("out of memory dequantizing model");
        return -1;
    }
    size_t off = 0;
    for (int i = 0; i < count; i++) {
        PalMatrix *W = list[i];
        if (!W->quantized || W->rows <= 0 || W->cols <= 0) continue;
        float *dst = buf + off;
        for (int o = 0; o < W->rows; o++) {
            const int8_t *row = W->q + (size_t)o * (size_t)W->cols;
            float sc = W->scale[o];
            float *d = dst + (size_t)o * (size_t)W->cols;
            for (int i2 = 0; i2 < W->cols; i2++) d[i2] = (float)row[i2] * sc;
        }
        W->deq = dst;
        off += (size_t)W->rows * (size_t)W->cols;
    }
    free(list);
    model->deqstorage = buf;
    model->deqstorage_floats = elems;
    return 0;
}

int pal_model_set_quant_mode(PalModel *model, int mode) {
    pal_clear_error();
    if (!model) {
        pal_errorf("model is NULL");
        return -1;
    }
    if (mode != PAL_QUANT_EXACT && mode != PAL_QUANT_DEQUANT && mode != PAL_QUANT_FAST) {
        pal_errorf("unknown quant mode %d", mode);
        return -1;
    }
    if (mode == PAL_QUANT_FAST && !(pal_cpu_features() & PAL_CPU_DOTPROD)) {
        pal_errorf("fast int8 mode needs AVX2 or NEON dot-product support (kernel %s)",
                   pal_kernel_name());
        return -1;
    }
    if (mode == PAL_QUANT_DEQUANT && model->quantized && !model->deqstorage) {
        if (pal_dequantize_model(model) != 0) return -1;
    }
    PalMatrix **list = NULL;
    int count = 0;
    pal_model_matrices(model, &list, &count);
    if (list) {
        for (int i = 0; i < count; i++) list[i]->qmode = mode;
        free(list);
    }
    model->quant_mode = mode;
    return 0;
}

int pal_model_quant_mode(const PalModel *model) {
    return model ? model->quant_mode : PAL_QUANT_EXACT;
}

size_t pal_model_resident_bytes(const PalModel *model) {
    if (!model) return 0;
    return model->fstorage_floats * sizeof(float) + model->qstorage_bytes +
           model->deqstorage_floats * sizeof(float);
}

static void pal_model_apply_env_mode(PalModel *model) {
    const char *env = getenv("PAL_QUANT");
    if (!env || !*env) return;
    int mode = -1;
    if (strcmp(env, "exact") == 0) mode = PAL_QUANT_EXACT;
    else if (strcmp(env, "dequant") == 0) mode = PAL_QUANT_DEQUANT;
    else if (strcmp(env, "fast") == 0) mode = PAL_QUANT_FAST;
    if (mode >= 0 && model->quantized) {
        if (pal_model_set_quant_mode(model, mode) != 0) {
            /* Environment asks for a mode this CPU cannot run; stay exact. */
            model->quant_mode = PAL_QUANT_EXACT;
        }
    }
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

#if PAL_HAVE_AVX2
static inline float pal_hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}
#endif

static inline float pal_dot_f32(const float *a, const float *b, int n) {
    int i = 0;
    float acc = 0.0f;
#if PAL_HAVE_AVX2
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        vacc = _mm256_add_ps(vacc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    acc = pal_hsum_avx2(vacc);
#elif PAL_HAVE_NEON
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        vacc = vmlaq_f32(vacc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
#if defined(__aarch64__)
    acc = vaddvq_f32(vacc);
#else
    float tmp[4];
    vst1q_f32(tmp, vacc);
    acc = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
#endif
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
}

#if !PAL_HAVE_AVX2
static inline int32_t pal_dot_i8_scalar_q(const int8_t *a, const int8_t *b, int n) {
    int32_t acc = 0;
    for (int i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}
#endif

/* int8 x int8 dot products (quantized-activation fast path). */

#if PAL_HAVE_AVX2
static inline int32_t pal_dot_i8q_avx2(const int8_t *a, const int8_t *b, int n) {
    __m256i acc = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i ax = _mm256_abs_epi8(vb);
        __m256i sq = _mm256_sign_epi8(va, vb);
        __m256i p16 = _mm256_maddubs_epi16(ax, sq);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t total = _mm_cvtsi128_si32(s);
    for (; i < n; i++) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
}
#endif

#if PAL_HAVE_NEON && defined(__aarch64__)
/* AArch64 SDOT is optional (ARMv8.2-A); this function is compiled with the
 * dot-product feature enabled and is only called after AT_HWCAP2 confirms it. */
__attribute__((target("+dotprod")))
static int32_t pal_dot_i8q_neon_dot(const int8_t *a, const int8_t *b, int n) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    for (; i + 16 <= n; i += 16) acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
    acc0 = vaddq_s32(acc0, acc1);
    int32_t total = vaddvq_s32(acc0);
    for (; i < n; i++) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
}
#endif

static inline int32_t pal_dot_i8q(const int8_t *a, const int8_t *b, int n) {
#if PAL_HAVE_AVX2
    return pal_dot_i8q_avx2(a, b, n);
#elif PAL_HAVE_NEON && defined(__aarch64__)
    if (pal_cpu_features() & PAL_CPU_DOTPROD) return pal_dot_i8q_neon_dot(a, b, n);
    return pal_dot_i8_scalar_q(a, b, n);
#else
    return pal_dot_i8_scalar_q(a, b, n);
#endif
}

/* Exact mode: widen int8 weights to fp32 on the fly and dot with fp32 x. */
static inline float pal_dot_i8(const int8_t *q, const float *x, int n) {
    int i = 0;
    float acc = 0.0f;
#if PAL_HAVE_AVX2
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m128i bytes = _mm_loadu_si128((const __m128i *)(const void *)(q + i));
        __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
        __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes, 8)));
        vacc0 = _mm256_add_ps(vacc0, _mm256_mul_ps(lo, _mm256_loadu_ps(x + i)));
        vacc1 = _mm256_add_ps(vacc1, _mm256_mul_ps(hi, _mm256_loadu_ps(x + i + 8)));
    }
    vacc0 = _mm256_add_ps(vacc0, vacc1);
    for (; i + 8 <= n; i += 8) {
        __m128i bytes = _mm_loadl_epi64((const __m128i *)(const void *)(q + i));
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
        vacc0 = _mm256_add_ps(vacc0, _mm256_mul_ps(vf, _mm256_loadu_ps(x + i)));
    }
    acc = pal_hsum_avx2(vacc0);
#elif PAL_HAVE_NEON
    float32x4_t vacc0 = vdupq_n_f32(0.0f);
    float32x4_t vacc1 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        int16x8_t qa = vmovl_s8(vld1_s8(q + i));
        int16x8_t qb = vmovl_s8(vld1_s8(q + i + 8));
        vacc0 = vmlaq_f32(vacc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qa))), vld1q_f32(x + i));
        vacc1 = vmlaq_f32(vacc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qa))), vld1q_f32(x + i + 4));
        vacc0 = vmlaq_f32(vacc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qb))), vld1q_f32(x + i + 8));
        vacc1 = vmlaq_f32(vacc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qb))), vld1q_f32(x + i + 12));
    }
    for (; i + 8 <= n; i += 8) {
        int16x8_t q16 = vmovl_s8(vld1_s8(q + i));
        float32x4_t lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
        float32x4_t hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
        vacc0 = vmlaq_f32(vacc0, lo, vld1q_f32(x + i));
        vacc1 = vmlaq_f32(vacc1, hi, vld1q_f32(x + i + 4));
    }
    vacc0 = vaddq_f32(vacc0, vacc1);
#if defined(__aarch64__)
    acc = vaddvq_f32(vacc0);
#else
    float tmp[4];
    vst1q_f32(tmp, vacc0);
    acc = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
#endif
    for (; i < n; i++) acc += (float)q[i] * x[i];
    return acc;
}

#define PAL_QUANT_MAX_COLS 4096

/* Symmetric per-vector quantization of an activation vector to int8. */
static void pal_quantize_act(const float *x, int n, int8_t *q, float *out_scale) {
    float amax = 0.0f;
    int i = 0;
#if PAL_HAVE_AVX2
    {
        __m256 vmax = _mm256_setzero_ps();
        const __m256 sm = _mm256_set1_ps(-0.0f);
        for (; i + 8 <= n; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sm, _mm256_loadu_ps(x + i)));
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vmax);
        for (int k = 0; k < 8; k++) if (tmp[k] > amax) amax = tmp[k];
    }
#elif PAL_HAVE_NEON
    {
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
        float tmp[4];
        vst1q_f32(tmp, vmax);
        for (int k = 0; k < 4; k++) if (tmp[k] > amax) amax = tmp[k];
    }
#endif
    for (; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        memset(q, 0, (size_t)n);
        *out_scale = 0.0f;
        return;
    }
    float inv = 127.0f / amax;
    i = 0;
#if PAL_HAVE_AVX2
    {
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256i vlo = _mm256_set1_epi32(-127);
        const __m256i vhi = _mm256_set1_epi32(127);
        for (; i + 8 <= n; i += 8) {
            __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
            qi = _mm256_min_epi32(_mm256_max_epi32(qi, vlo), vhi);
            __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi),
                                          _mm256_extracti128_si256(qi, 1));
            __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64((__m128i *)(void *)(q + i), p8);
        }
    }
#elif PAL_HAVE_NEON
    {
        const float32x4_t vinv = vdupq_n_f32(inv);
        const int32x4_t vlo = vdupq_n_s32(-127);
        const int32x4_t vhi = vdupq_n_s32(127);
        for (; i + 8 <= n; i += 8) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
            int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
            a = vmaxq_s32(vminq_s32(a, vhi), vlo);
            b = vmaxq_s32(vminq_s32(b, vhi), vlo);
            int16x8_t p16 = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
            vst1_s8(q + i, vmovn_s16(p16));
        }
    }
#endif
    for (; i < n; i++) {
        float v = x[i] * inv;
        int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[i] = (int8_t)qi;
    }
    *out_scale = amax / 127.0f;
}

typedef struct {
    const PalMatrix *W;
    const float *x;
    const int8_t *xq;
    const float *b;
    float *y;
    float xscale;
    int kind; /* 0 fp32, 1 exact int8, 2 dequantized fp32, 3 fast int8 */
} PalMatvecJob;

static void pal_matvec_rows(void *vctx, int o0, int o1) {
    PalMatvecJob *j = (PalMatvecJob *)vctx;
    const PalMatrix *W = j->W;
    const int cols = W->cols;
    const float *b = j->b;
    float *y = j->y;
    switch (j->kind) {
        case 0:
            for (int o = o0; o < o1; o++) {
                const float *row = W->f + (size_t)o * (size_t)cols;
                y[o] = pal_dot_f32(row, j->x, cols) + (b ? b[o] : 0.0f);
            }
            break;
        case 1:
            for (int o = o0; o < o1; o++) {
                const int8_t *row = W->q + (size_t)o * (size_t)cols;
                y[o] = W->scale[o] * pal_dot_i8(row, j->x, cols) + (b ? b[o] : 0.0f);
            }
            break;
        case 2:
            for (int o = o0; o < o1; o++) {
                const float *row = W->deq + (size_t)o * (size_t)cols;
                y[o] = pal_dot_f32(row, j->x, cols) + (b ? b[o] : 0.0f);
            }
            break;
        default:
            for (int o = o0; o < o1; o++) {
                const int8_t *row = W->q + (size_t)o * (size_t)cols;
                int32_t d = pal_dot_i8q(row, j->xq, cols);
                y[o] = (float)d * (W->scale[o] * j->xscale) + (b ? b[o] : 0.0f);
            }
            break;
    }
}

/* y[o] = (W @ x)[o] + (b ? b[o] : 0), W is row-major [out_dim, in_dim]. */
static void pal_matvec(const PalMatrix *W, const float *x, const float *b, float *y) {
    const int rows = W->rows;
    const int cols = W->cols;
    if (rows <= 0) return;
    PalMatvecJob j;
    j.W = W;
    j.x = x;
    j.xq = NULL;
    j.b = b;
    j.y = y;
    j.xscale = 1.0f;
    int8_t xq[PAL_QUANT_MAX_COLS];
    if (!W->quantized) {
        j.kind = 0;
    } else if (W->qmode == PAL_QUANT_DEQUANT && W->deq) {
        j.kind = 2;
    } else if (W->qmode == PAL_QUANT_FAST && (pal_cpu_features() & PAL_CPU_DOTPROD) &&
               rows >= 16 && cols > 0 && cols <= PAL_QUANT_MAX_COLS) {
        j.kind = 3;
        j.xq = xq;
        pal_quantize_act(x, cols, xq, &j.xscale);
    } else {
        j.kind = 1;
    }
    if ((long long)rows * (long long)cols >= PAL_PARALLEL_MIN_WORK &&
        pal_threads_resolve() > 1) {
        pal_parallel_for(rows, pal_matvec_rows, &j);
    } else {
        pal_matvec_rows(&j, 0, rows);
    }
}

static void pal_embed_copy(const PalMatrix *W, int token, float *out) {
    const int cols = W->cols;
    if (!W->quantized) {
        memcpy(out, W->f + (size_t)token * (size_t)cols, (size_t)cols * sizeof(float));
    } else {
        const int8_t *row = W->q + (size_t)token * (size_t)cols;
        const float sc = W->scale[token];
        for (int i = 0; i < cols; i++) out[i] = (float)row[i] * sc;
    }
}

static void pal_embed_add(const PalMatrix *W, int token, float *out) {
    const int cols = W->cols;
    if (!W->quantized) {
        const float *row = W->f + (size_t)token * (size_t)cols;
        for (int i = 0; i < cols; i++) out[i] += row[i];
    } else {
        const int8_t *row = W->q + (size_t)token * (size_t)cols;
        const float sc = W->scale[token];
        for (int i = 0; i < cols; i++) out[i] += (float)row[i] * sc;
    }
}

/* GELU(x) = 0.5 x (1 + erf(x / sqrt(2))).
 *
 * erf is evaluated with the Abramowitz-Stegun 7.1.26 rational approximation
 * (|error| < 1.5e-7) and a vectorized exp(-z^2), which keeps GELU within
 * ~1e-6 of erff() while running fully in SIMD lanes.  The scalar path uses
 * the same formula so every kernel agrees to float rounding. */
static inline float pal_gelu_scalar(float v) {
    float z = v * 0.70710678118654752440f;
    float az = fabsf(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float poly = t * (0.254829592f +
                      t * (-0.284496736f +
                           t * (1.421413741f +
                                t * (-1.453152027f + t * 1.061405429f))));
    float q = poly * expf(-az * az);
    return v >= 0.0f ? v * (1.0f - 0.5f * q) : v * (0.5f * q);
}

#if PAL_HAVE_AVX2
/* exp(a) for a <= 0; degree-7 minimax-style Taylor on r = a - k ln2. */
static inline __m256 pal_exp_neg_avx2(__m256 a) {
    a = _mm256_max_ps(a, _mm256_set1_ps(-87.0f));
    __m256 y = _mm256_mul_ps(a, _mm256_set1_ps(1.44269504088896341f));
    __m256 kf = _mm256_round_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(a, _mm256_mul_ps(kf, _mm256_set1_ps(0.6931471805599453f)));
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_add_ps(_mm256_set1_ps(1.0f / 720.0f), _mm256_mul_ps(p, r));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f / 120.0f), _mm256_mul_ps(p, r));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f / 24.0f), _mm256_mul_ps(p, r));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f / 6.0f), _mm256_mul_ps(p, r));
    p = _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(p, r));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(p, r));
    p = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(p, r));
    __m256i k = _mm256_cvtps_epi32(kf);
    __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(bits));
}

static void pal_gelu_avx2(float *x, int n) {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 pcoef = _mm256_set1_ps(0.3275911f);
    const __m256 a1 = _mm256_set1_ps(0.254829592f);
    const __m256 a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 a3 = _mm256_set1_ps(1.421413741f);
    const __m256 a4 = _mm256_set1_ps(-1.453152027f);
    const __m256 a5 = _mm256_set1_ps(1.061405429f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 z = _mm256_mul_ps(v, inv_sqrt2);
        __m256 az = _mm256_andnot_ps(signmask, z);
        __m256 t = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(pcoef, az)));
        __m256 poly = _mm256_add_ps(a4, _mm256_mul_ps(a5, t));
        poly = _mm256_add_ps(a3, _mm256_mul_ps(poly, t));
        poly = _mm256_add_ps(a2, _mm256_mul_ps(poly, t));
        poly = _mm256_add_ps(a1, _mm256_mul_ps(poly, t));
        poly = _mm256_mul_ps(poly, t);
        __m256 q = _mm256_mul_ps(poly, pal_exp_neg_avx2(_mm256_mul_ps(_mm256_sub_ps(zero, az), az)));
        __m256 half_q = _mm256_mul_ps(half, q);
        __m256 pos = _mm256_mul_ps(v, _mm256_sub_ps(one, half_q));
        __m256 neg = _mm256_mul_ps(v, half_q);
        __m256 ge = _mm256_cmp_ps(v, zero, _CMP_GE_OQ);
        _mm256_storeu_ps(x + i, _mm256_blendv_ps(neg, pos, ge));
    }
    for (; i < n; i++) x[i] = pal_gelu_scalar(x[i]);
}
#endif

#if PAL_HAVE_NEON
static inline float32x4_t pal_exp_neg_neon(float32x4_t a) {
    a = vmaxq_f32(a, vdupq_n_f32(-87.0f));
    float32x4_t y = vmulq_f32(a, vdupq_n_f32(1.44269504088896341f));
    int32x4_t k = vcvtnq_s32_f32(y);
    float32x4_t kf = vcvtq_f32_s32(k);
    float32x4_t r = vsubq_f32(a, vmulq_f32(kf, vdupq_n_f32(0.6931471805599453f)));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vmlaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(bits));
}

static void pal_gelu_neon(float *x, int n) {
    const float32x4_t inv_sqrt2 = vdupq_n_f32(0.70710678118654752440f);
    const float32x4_t pcoef = vdupq_n_f32(0.3275911f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t z = vmulq_f32(v, inv_sqrt2);
        float32x4_t az = vabsq_f32(z);
        float32x4_t t = vdivq_f32(one, vfmaq_f32(one, pcoef, az));
        float32x4_t p = vdupq_n_f32(1.061405429f);
        p = vfmaq_f32(vdupq_n_f32(-1.453152027f), p, t);
        p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t);
        p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t);
        p = vfmaq_f32(vdupq_n_f32(0.254829592f), p, t);
        p = vmulq_f32(p, t);
        float32x4_t q = vmulq_f32(p, pal_exp_neg_neon(vmulq_f32(vnegq_f32(az), az)));
        float32x4_t half_q = vmulq_f32(vdupq_n_f32(0.5f), q);
        float32x4_t pos = vmulq_f32(v, vsubq_f32(one, half_q));
        float32x4_t neg = vmulq_f32(v, half_q);
        uint32x4_t ge = vcgeq_f32(v, vdupq_n_f32(0.0f));
        vst1q_f32(x + i, vbslq_f32(ge, pos, neg));
    }
    for (; i < n; i++) x[i] = pal_gelu_scalar(x[i]);
}
#endif

static void pal_activate(float *x, int n, int is_gelu) {
    if (is_gelu) {
#if PAL_HAVE_AVX2
        pal_gelu_avx2(x, n);
#elif PAL_HAVE_NEON
        pal_gelu_neon(x, n);
#else
        for (int i = 0; i < n; i++) x[i] = pal_gelu_scalar(x[i]);
#endif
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

    pal_embed_copy(&model->embed, token, h);

    /* The selector sees the raw token embedding (before position addition), as
     * in PalimpsestModel.forward/stream. */
    if (model->use_write_selector) {
        pal_matvec(&model->sel_w, h, model->sel_b, sel);
        for (int j = 0; j < H; j++) {
            float s = pal_sigmoid(sel[j]);
            if (model->hard_write_selector) s = s > 0.5f ? 1.0f : 0.0f;
            sel[j] = s;
        }
    }
    if (model->use_position_embeddings) {
        pal_embed_add(&model->pos_embed, (int)state->position, h);
    }

    for (int l = 0; l < model->n_layer; l++) {
        const PalLayer *ly = &model->layers[l];
        float *base = state->state + (size_t)l * state->layer_stride;
        float *S = base;
        float *prev = base + (size_t)H * (size_t)dh * (size_t)dh;

        pal_layernorm(h, ly->ln1_w, ly->ln1_b, xnorm, D, eps);
        pal_matvec(&ly->q_w, xnorm, NULL, q);
        pal_matvec(&ly->k_w, xnorm, NULL, k);
        pal_matvec(&ly->v_w, xnorm, NULL, v);
        if (model->rule != PAL_RULE_HEBBIAN) {
            /* Delta rules use F.normalize(k, dim=-1) on each head; `prev`
             * carries this normalized key for the next token's write. */
            for (int j = 0; j < H; j++) {
                float *kj = k + (size_t)j * (size_t)dh;
                double ss = 0.0;
                for (int d = 0; d < dh; d++) ss += (double)kj[d] * (double)kj[d];
                float norm = sqrtf((float)ss);
                float denom = norm > 1e-12f ? norm : 1e-12f;
                float inv = 1.0f / denom;
                for (int d = 0; d < dh; d++) kj[d] *= inv;
            }
        }
        pal_matvec(&ly->g_w, xnorm, ly->g_b, gvec);
        pal_matvec(&ly->w_w, xnorm, ly->w_b, wvec);
        for (int j = 0; j < H; j++) {
            gvec[j] = pal_sigmoid(gvec[j]);
            float wv = pal_sigmoid(wvec[j]);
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
            if (model->rule == PAL_RULE_HEBBIAN) {
                float qkprev = pal_dot_f32(qj, pj, dh);
                float intra = wv * qkprev;
                for (int d = 0; d < dh; d++) {
                    const float *row = Sj + (size_t)d * (size_t)dh;
                    float dot = pal_dot_f32(row, qj, dh);
                    yj[d] = g * dot + intra * vj[d];
                }
                for (int d = 0; d < dh; d++) {
                    float *row = Sj + (size_t)d * (size_t)dh;
                    float coeff = wv * vj[d];
                    for (int e = 0; e < dh; e++) row[e] = g * row[e] + coeff * pj[e];
                }
            } else {
                /* Exact per-token delta recurrence (oracle in scan_delta):
                 *   S <- a*S; err = v - S prev; S <- S + w * err outer prev;
                 *   y = S q; prev <- normalized current key.
                 * For delta a = 1; for gated-delta a = retention gate g. */
                float a = model->rule == PAL_RULE_GATED_DELTA ? g : 1.0f;
                for (int d = 0; d < dh; d++) {
                    float *row = Sj + (size_t)d * (size_t)dh;
                    for (int e = 0; e < dh; e++) row[e] *= a;
                }
                for (int d = 0; d < dh; d++) {
                    float *row = Sj + (size_t)d * (size_t)dh;
                    float dot = pal_dot_f32(row, pj, dh);
                    float err = vj[d] - dot;
                    float coeff = wv * err;
                    for (int e = 0; e < dh; e++) row[e] += coeff * pj[e];
                }
                for (int d = 0; d < dh; d++) {
                    const float *row = Sj + (size_t)d * (size_t)dh;
                    float dot = pal_dot_f32(row, qj, dh);
                    yj[d] = dot;
                }
            }
            memcpy(pj, kj, (size_t)dh * sizeof(float));
        }
        pal_matvec(&ly->o_w, y, NULL, proj);
        for (int i = 0; i < D; i++) h[i] += proj[i];

        pal_layernorm(h, ly->ln2_w, ly->ln2_b, xnorm, D, eps);
        pal_matvec(&ly->fc1_w, xnorm, ly->fc1_b, hidden);
        pal_activate(hidden, FF, model->act_gelu);
        pal_matvec(&ly->fc2_w, hidden, ly->fc2_b, proj);
        for (int i = 0; i < D; i++) h[i] += proj[i];
    }
    pal_layernorm(h, model->lnf_w, model->lnf_b, xnorm, D, eps);
    pal_matvec(&model->lm_head, xnorm, NULL, logits);
    state->position++;
    return 0;
}

typedef struct {
    float score;
    int idx;
} PalSampleItem;

static int pal_sample_cmp(const void *a, const void *b) {
    const PalSampleItem *x = (const PalSampleItem *)a;
    const PalSampleItem *y = (const PalSampleItem *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return x->idx < y->idx ? -1 : (x->idx > y->idx ? 1 : 0);
}

static uint64_t pal_rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

int pal_sample(const float *logits, int n, float temperature, int top_k, float top_p,
               uint64_t *rng_state) {
    pal_clear_error();
    if (!logits || n <= 0) {
        pal_errorf("logits are empty");
        return -1;
    }
    if (!(temperature > 0.0f) || top_k == 1) return pal_argmax(logits, n);
    if (!rng_state) {
        pal_errorf("rng_state is required for sampling");
        return -1;
    }
    if (*rng_state == 0) *rng_state = 0x9E3779B97F4A7C15ULL;
    PalSampleItem *items = (PalSampleItem *)malloc((size_t)n * sizeof(PalSampleItem));
    if (!items) {
        pal_errorf("out of memory sampling");
        return -1;
    }
    float inv_temp = 1.0f / temperature;
    for (int i = 0; i < n; i++) {
        float s = logits[i] * inv_temp;
        if (isnan(s)) s = -INFINITY;
        items[i].score = s;
        items[i].idx = i;
    }
    qsort(items, (size_t)n, sizeof(PalSampleItem), pal_sample_cmp);
    if (items[0].score == -INFINITY) {
        free(items);
        pal_errorf("all candidate logits are non-finite");
        return -1;
    }
    int m = n;
    if (top_k > 0 && top_k < m) m = top_k;
    double *probs = (double *)malloc((size_t)m * sizeof(double));
    if (!probs) {
        free(items);
        pal_errorf("out of memory sampling");
        return -1;
    }
    double max_score = (double)items[0].score;
    double sum = 0.0;
    for (int i = 0; i < m; i++) {
        probs[i] = exp((double)items[i].score - max_score);
        sum += probs[i];
    }
    int keep = m;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        double cumulative = 0.0;
        keep = m;
        for (int i = 0; i < m; i++) {
            cumulative += probs[i] / sum;
            if (cumulative >= (double)top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double kept_sum = 0.0;
    for (int i = 0; i < keep; i++) kept_sum += probs[i];
    double u = (double)(pal_rng_next(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * kept_sum;
    double cumulative = 0.0;
    int chosen = items[keep - 1].idx;
    for (int i = 0; i < keep; i++) {
        cumulative += probs[i];
        if (cumulative > target) {
            chosen = items[i].idx;
            break;
        }
    }
    free(probs);
    free(items);
    return chosen;
}

int pal_byte_tokenize(const char *text, size_t text_len, int vocab_size, int *out,
                      int out_cap) {
    pal_clear_error();
    if (text_len > (size_t)INT_MAX || text_len > (size_t)out_cap) {
        pal_errorf("text is too long for output buffer");
        return -1;
    }
    if (text_len > 0 && (!text || !out)) {
        pal_errorf("text and output buffer are required");
        return -1;
    }
    for (size_t i = 0; i < text_len; i++) {
        int tok = (int)(unsigned char)text[i];
        if (tok >= vocab_size) {
            pal_errorf("byte %d cannot be represented in vocab_size %d", tok, vocab_size);
            return -1;
        }
        out[i] = tok;
    }
    return (int)text_len;
}
