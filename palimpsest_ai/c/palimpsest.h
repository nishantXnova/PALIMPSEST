/* Palimpsest native CPU runtime (v1, Hebbian/delta/gated-delta, batch=1).
 *
 * Small dependency-free C11 library for running a PALMDL1 model exported by
 * `model.save_portable("model.plm")` (optionally with quantize="int8").
 * State is a fixed set of fp32 fast-weight matrices plus the last-key carry
 * per layer; `pal_step` streams one token at a time and never grows memory
 * with context length.  `PALSTS1` state files interoperate with the
 * Python/PyTorch package, so a session can move between training and an
 * edge/native process.
 *
 * Build: cc -O3 -std=c11 -pthread palimpsest.c ... -lm   (POSIX; link
 * -pthread for the optional worker pool).  Compile with -mavx2 on x86-64 for
 * AVX2, or with an AArch64/ARMv8 target (NEON is automatic for arm64-v8a
 * Android; NEON dot-product instructions are detected at runtime via
 * HWCAP2_ASIMDDP, with /proc/cpuinfo "asimddp" as a fallback on vendor kernels
 * that omit that auxiliary vector entry, and reached only when present).
 * `pal_simd_name()`, `pal_kernel_name()` and `pal_cpu_features()` report what
 * is active.  Runtime threads (PAL_THREADS / pal_set_threads) and int8 compute
 * modes (PAL_QUANT / pal_model_set_quant_mode) are opt-in; defaults keep output
 * and measurements unchanged (1 thread, PAL_QUANT_EXACT).
 * License: Apache-2.0 (same as the rest of Palimpsest).
 */
#ifndef PALIMPSEST_H
#define PALIMPSEST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PalModel PalModel;
typedef struct PalState PalState;

/* Last error message for the calling thread's most recent failed call.
 * The returned pointer is valid until the next API call and is never NULL. */
const char *pal_last_error(void);

/* Which compiled matrix kernel is active: "scalar", "avx2", or "neon". */
const char *pal_simd_name(void);

/* Model loading / inspection.  Returns NULL on error (see pal_last_error).
 * `pal_model_load_mem` parses a PALMDL1 image already held in memory (the
 * bytes are copied into the model; the caller's buffer may be freed after the
 * call returns).  It uses the same validation (magic, lengths, CRC32) as
 * `pal_model_load`. */
PalModel *pal_model_load(const char *path);
PalModel *pal_model_load_mem(const void *data, size_t len);
void pal_model_free(PalModel *model);
int pal_model_vocab_size(const PalModel *model);
int pal_model_d_model(const PalModel *model);
int pal_model_n_layer(const PalModel *model);
int pal_model_n_head(const PalModel *model);
int pal_model_d_ff(const PalModel *model);
size_t pal_model_param_count(const PalModel *model);
size_t pal_model_state_bytes(const PalModel *model);
const char *pal_model_rule_name(const PalModel *model);
const char *pal_model_tokenizer_name(const PalModel *model);
int pal_model_quantized(const PalModel *model);

/* --- Threads, kernels and quantized compute modes ------------------------- */

/* Worker threads used by the matrix-vector kernels.  Batch size is still 1;
 * rows are independent, so output is bit-identical for any thread count.
 * `threads == 0` picks an automatic count (CPUs this process may actually run
 * on by affinity mask, capped at 8); explicit counts are clamped to that same
 * set.  Returns the effective count now in effect (always >= 1).  Call before
 * inference and do not race it against pal_step() on the same model. */
int pal_set_threads(int threads);
int pal_get_threads(void);

/* Capability flags reported by pal_cpu_features(). */
enum {
    PAL_CPU_SIMD = 1 << 0,     /* AVX2 (x86-64) or NEON (AArch64/ARM) */
    PAL_CPU_DOTPROD = 1 << 1   /* fast int8 x int8 dot product available */
};
int pal_cpu_features(void);
/* Matrix kernel actually compiled/running, e.g. "avx2", "neon+dotprod",
 * "neon" or "scalar".  `pal_simd_name()` stays the 3-way SIMD name. */
const char *pal_kernel_name(void);

/* Compute modes for int8-quantized models (PALMDL1 weights stored as int8):
 *   PAL_QUANT_EXACT   (default) fp32 matvec, weights widened row by row
 *   PAL_QUANT_DEQUANT fp32 matvec on weights widened once at load; faster,
 *                     resident memory grows from 1 to 4 bytes per weight
 *   PAL_QUANT_FAST    int8 weights x int8 activations (per-vector scale)
 *                     dot product; fastest where PAL_CPU_DOTPROD is set,
 *                     logits are approximate (see docs/NATIVE_RUNTIME.md)
 * Modes only affect the model they are set on; fp32 models are unchanged. */
enum { PAL_QUANT_EXACT = 0, PAL_QUANT_DEQUANT = 1, PAL_QUANT_FAST = 2 };
int pal_model_set_quant_mode(PalModel *model, int mode);
int pal_model_quant_mode(const PalModel *model);
const char *pal_quant_mode_name(int mode);
/* Resident bytes of weight storage (fp32 + int8 + dequantized copies). */
size_t pal_model_resident_bytes(const PalModel *model);
/* Stop the worker pool (e.g. before unloading the library); inference keeps
 * working single-threaded afterwards. */
void pal_shutdown(void);

/* Per-stream state.  Allocate once, reuse across tokens; memory is constant. */
PalState *pal_state_new(const PalModel *model);
void pal_state_free(PalState *state);
int pal_state_reset(PalState *state);
long long pal_state_position(const PalState *state);
size_t pal_state_memory_bytes(const PalState *state);

/* Load/save portable PALSTS1 state.  Loading requires batch_size == 1 and a
 * state matching this model's geometry.  Saves are valid for the Python
 * `PalimpsestState.load()` and for other PALSTS1 readers.  Returns 0 on
 * success, -1 on error. */
PalState *pal_state_load(const PalModel *model, const char *path);
int pal_state_save(const PalModel *model, const PalState *state, const char *path);

/* Stream one token id (0 <= token < vocab_size).  Writes vocab_size fp32
 * logits and advances the state by one position.  Returns 0 on success. */
int pal_step(const PalModel *model, PalState *state, int token, float *logits);

/* Index of the largest logit (ties: lowest index, matching torch.argmax). */
int pal_argmax(const float *logits, int n);

/* Sample one token id from logits.  temperature <= 0 (or top_k == 1) is
 * greedy argmax.  top_k <= 0 disables the top-k cut; top_p <= 0 or >= 1
 * disables nucleus filtering.  `rng_state` is advanced for sampled calls;
 * pass NULL only when doing greedy decoding.  Deterministic for a fixed
 * non-zero seed (xorshift64*).  Returns token id or -1 on error. */
int pal_sample(const float *logits, int n, float temperature, int top_k, float top_p,
               uint64_t *rng_state);

/* In-C byte tokenizer matching palimpsest_ai.ByteTokenizer: each UTF-8/raw
 * byte is a token 0..255.  Encodes `text_len` bytes into out[0..out_cap);
 * returns the token count or -1 if output is too small or a byte id cannot be
 * represented in vocab_size. */
int pal_byte_tokenize(const char *text, size_t text_len, int vocab_size, int *out,
                      int out_cap);

#ifdef __cplusplus
}
#endif

#endif /* PALIMPSEST_H */
