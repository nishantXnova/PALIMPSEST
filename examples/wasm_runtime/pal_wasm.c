/* WebAssembly harness for the Palimpsest C runtime.
 *
 * Built with zig cc targeting wasm32-wasi and driven from a browser page via
 * plain WebAssembly + a tiny WASI shim (examples/wasm_runtime/index.html).
 * The model bytes are loaded with pal_model_load_mem(), so no filesystem is
 * needed.  Everything here is a thin wrapper: math, formats, sampling and
 * threading stay in palimpsest.c.
 *
 * License: Apache-2.0, same as the rest of Palimpsest.
 */
#include "palimpsest.h"
#include <stdlib.h>
#include <string.h>

#define WASM_EXPORT(name) __attribute__((export_name(name)))

static PalModel *g_model = NULL;
static PalState *g_state = NULL;
static float *g_logits = NULL;
static int g_vocab = 0;

static void wasm_unload(void) {
    if (g_state) {
        pal_state_free(g_state);
        g_state = NULL;
    }
    if (g_model) {
        pal_model_free(g_model);
        g_model = NULL;
    }
    free(g_logits);
    g_logits = NULL;
    g_vocab = 0;
}

WASM_EXPORT("pal_wasm_alloc")
void *pal_wasm_alloc(unsigned int n) { return malloc(n ? (size_t)n : 1); }

WASM_EXPORT("pal_wasm_free")
void pal_wasm_free(void *p) { free(p); }

WASM_EXPORT("pal_wasm_load")
int pal_wasm_load(const void *data, unsigned int len) {
    wasm_unload();
    PalModel *m = pal_model_load_mem(data, (size_t)len);
    if (!m) return -1;
    PalState *s = pal_state_new(m);
    if (!s) {
        pal_model_free(m);
        return -2;
    }
    int vocab = pal_model_vocab_size(m);
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    if (!logits) {
        pal_state_free(s);
        pal_model_free(m);
        return -3;
    }
    g_model = m;
    g_state = s;
    g_logits = logits;
    g_vocab = vocab;
    return 0;
}

WASM_EXPORT("pal_wasm_unload")
void pal_wasm_unload(void) { wasm_unload(); }

WASM_EXPORT("pal_wasm_set_quant")
int pal_wasm_set_quant(int mode) {
    if (!g_model) return -1;
    return pal_model_set_quant_mode(g_model, mode);
}

WASM_EXPORT("pal_wasm_quant_mode")
int pal_wasm_quant_mode(void) { return g_model ? pal_model_quant_mode(g_model) : -1; }

WASM_EXPORT("pal_wasm_quantized")
int pal_wasm_quantized(void) { return g_model ? pal_model_quantized(g_model) : -1; }

WASM_EXPORT("pal_wasm_kernel")
const char *pal_wasm_kernel(void) { return pal_kernel_name(); }

WASM_EXPORT("pal_wasm_simd")
const char *pal_wasm_simd(void) { return pal_simd_name(); }

WASM_EXPORT("pal_wasm_cpu_features")
int pal_wasm_cpu_features(void) { return pal_cpu_features(); }

WASM_EXPORT("pal_wasm_last_error")
const char *pal_wasm_last_error(void) { return pal_last_error(); }

WASM_EXPORT("pal_wasm_rule")
const char *pal_wasm_rule(void) { return g_model ? pal_model_rule_name(g_model) : "none"; }

WASM_EXPORT("pal_wasm_tokenizer")
const char *pal_wasm_tokenizer(void) {
    return g_model ? pal_model_tokenizer_name(g_model) : "none";
}

WASM_EXPORT("pal_wasm_vocab")
int pal_wasm_vocab(void) { return g_vocab; }

WASM_EXPORT("pal_wasm_params")
double pal_wasm_params(void) {
    return g_model ? (double)pal_model_param_count(g_model) : 0.0;
}

WASM_EXPORT("pal_wasm_state_bytes")
double pal_wasm_state_bytes(void) {
    return g_model ? (double)pal_model_state_bytes(g_model) : 0.0;
}

WASM_EXPORT("pal_wasm_resident_bytes")
double pal_wasm_resident_bytes(void) {
    return g_model ? (double)pal_model_resident_bytes(g_model) : 0.0;
}

WASM_EXPORT("pal_wasm_logits_ptr")
float *pal_wasm_logits_ptr(void) { return g_logits; }

WASM_EXPORT("pal_wasm_reset")
int pal_wasm_reset(void) {
    if (!g_state) return -1;
    return pal_state_reset(g_state);
}

WASM_EXPORT("pal_wasm_step")
int pal_wasm_step(int token) {
    if (!g_model || !g_state) return -1;
    return pal_step(g_model, g_state, token, g_logits);
}

/* Reset state, then run `warmup` steps cycling tokens[0..ntokens-1]. */
WASM_EXPORT("pal_wasm_warmup")
int pal_wasm_warmup(unsigned int warmup, const int *tokens, int ntokens) {
    if (!g_model || !g_state || !tokens || ntokens <= 0) return -1;
    if (pal_state_reset(g_state) != 0) return -2;
    for (unsigned int i = 0; i < warmup; i++) {
        if (pal_step(g_model, g_state, tokens[i % (unsigned int)ntokens], g_logits) != 0)
            return -3;
    }
    return 0;
}

/* Continue from the current state for `steps` steps cycling tokens.  The page
 * times this call with performance.now(); the C side does no timing. */
WASM_EXPORT("pal_wasm_timed")
int pal_wasm_timed(unsigned int steps, const int *tokens, int ntokens) {
    if (!g_model || !g_state || !tokens || ntokens <= 0) return -1;
    for (unsigned int i = 0; i < steps; i++) {
        if (pal_step(g_model, g_state, tokens[i % (unsigned int)ntokens], g_logits) != 0)
            return -2;
    }
    return 0;
}

/* Greedy byte generation (mirrors the CLI's `talk --temperature 0`): feed the
 * prompt bytes, then pick argmax tokens.  `out` receives prompt + generated
 * bytes; returns the total byte count, or negative on error. */
WASM_EXPORT("pal_wasm_talk_greedy")
int pal_wasm_talk_greedy(const unsigned char *prompt, int plen, int max_new,
                         unsigned char *out, int out_cap) {
    if (!g_model || !g_state || !prompt || !out || plen < 0 || max_new < 0) return -1;
    if (g_vocab != 256 || strcmp(pal_model_tokenizer_name(g_model), "byte") != 0) return -2;
    if (plen + max_new > out_cap) return -3;
    if (pal_state_reset(g_state) != 0) return -4;
    int total = 0;
    for (int i = 0; i < plen; i++) {
        if (pal_step(g_model, g_state, (int)prompt[i], g_logits) != 0) return -5;
        out[total++] = prompt[i];
    }
    for (int i = 0; i < max_new; i++) {
        int next = pal_argmax(g_logits, g_vocab);
        if (next < 0) return -6;
        out[total++] = (unsigned char)next;
        if (pal_step(g_model, g_state, next, g_logits) != 0) return -5;
    }
    return total;
}
