/* Palimpsest native CPU runtime (v1, Hebbian rule, batch size 1).
 *
 * Small dependency-free C11 library for running a PALMDL1 model exported by
 * `model.save_portable("model.plm")`.  State is a fixed set of fp32 fast-weight
 * matrices plus the last-key carry per layer; `pal_step` streams one token at
 * a time and never grows memory with context length.  `PALSTS1` state files
 * interoperate with the Python/PyTorch package, so a session can move between
 * training and an edge/native process.
 *
 * Build: cc -O3 -std=c11 -c palimpsest.c -lm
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

/* Model loading / inspection.  Returns NULL on error (see pal_last_error). */
PalModel *pal_model_load(const char *path);
void pal_model_free(PalModel *model);
int pal_model_vocab_size(const PalModel *model);
int pal_model_d_model(const PalModel *model);
int pal_model_n_layer(const PalModel *model);
int pal_model_n_head(const PalModel *model);
int pal_model_d_ff(const PalModel *model);
size_t pal_model_param_count(const PalModel *model);
size_t pal_model_state_bytes(const PalModel *model);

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

#ifdef __cplusplus
}
#endif

#endif /* PALIMPSEST_H */
