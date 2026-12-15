/* Command-line driver for the Palimpsest native CPU runtime.
 *
 * Commands:
 *   palimpsest_cli info MODEL
 *   palimpsest_cli logits MODEL --tokens 1,2,3 --out logits.f32
 *                    [--state-in FILE] [--state-out FILE]
 *   palimpsest_cli generate MODEL --tokens 1,2,3 --max-new 16
 *                    [--out tokens.txt] [--state-in FILE] [--state-out FILE]
 *   palimpsest_cli bench MODEL --tokens 1,2,3 --steps 1000 [--warmup 16]
 *
 * Build (from repository root):
 *   cc -O3 -std=c11 palimpsest_ai/c/palimpsest.c \
 *      palimpsest_ai/c/palimpsest_cli.c -lm -o build/palimpsest_cli
 */
#include "palimpsest.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void fail_usage(const char *msg) {
    if (msg) fprintf(stderr, "error: %s\n", msg);
    fprintf(stderr, "usage: palimpsest_cli <info|logits|generate|bench> MODEL [options]\n");
}

static int parse_int(const char *s, int *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *ep = NULL;
    long v = strtol(s, &ep, 10);
    if (errno || ep == s || *ep != '\0' || v < -2147483647L || v > 2147483647L) return -1;
    *out = (int)v;
    return 0;
}

static int parse_tokens(const char *s, int **out, int *out_n) {
    if (!s || !*s) return -1;
    int cap = 16;
    int n = 0;
    int *tokens = (int *)malloc((size_t)cap * sizeof(int));
    if (!tokens) return -1;
    const char *p = s;
    for (;;) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) {
            free(tokens);
            return -1;
        }
        char *ep = NULL;
        errno = 0;
        long v = strtol(p, &ep, 10);
        if (errno || ep == p || v < 0 || v > 2147483647L) {
            free(tokens);
            return -1;
        }
        if (n == cap) {
            int new_cap = cap * 2;
            int *grown = (int *)realloc(tokens, (size_t)new_cap * sizeof(int));
            if (!grown) {
                free(tokens);
                return -1;
            }
            tokens = grown;
            cap = new_cap;
        }
        tokens[n++] = (int)v;
        while (*ep == ' ' || *ep == '\t') ep++;
        if (*ep == '\0') break;
        if (*ep != ',') {
            free(tokens);
            return -1;
        }
        p = ep + 1;
    }
    *out = tokens;
    *out_n = n;
    return 0;
}

static PalState *state_from_arg(const PalModel *model, const char *state_in) {
    if (state_in) return pal_state_load(model, state_in);
    return pal_state_new(model);
}

static int cmd_info(const PalModel *model) {
    printf("vocab_size=%d\n", pal_model_vocab_size(model));
    printf("d_model=%d\n", pal_model_d_model(model));
    printf("n_layer=%d\n", pal_model_n_layer(model));
    printf("n_head=%d\n", pal_model_n_head(model));
    printf("d_ff=%d\n", pal_model_d_ff(model));
    printf("parameters=%zu\n", pal_model_param_count(model));
    printf("state_bytes=%zu\n", pal_model_state_bytes(model));
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fail_usage(argc == 2 ? argv[1] : NULL);
        return 2;
    }
    const char *cmd = argv[1];
    const char *model_path = argv[2];
    const char *tokens_arg = NULL;
    const char *out_path = NULL;
    const char *state_in = NULL;
    const char *state_out = NULL;
    int max_new = 0;
    int steps = 0;
    int warmup = 0;
    int has_max_new = 0;

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens_arg = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--state-in") == 0 && i + 1 < argc) {
            state_in = argv[++i];
        } else if (strcmp(argv[i], "--state-out") == 0 && i + 1 < argc) {
            state_out = argv[++i];
        } else if (strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) {
            if (parse_int(argv[++i], &max_new) != 0 || max_new < 0) {
                fail_usage("--max-new needs a non-negative integer");
                return 2;
            }
            has_max_new = 1;
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            if (parse_int(argv[++i], &steps) != 0 || steps < 1) {
                fail_usage("--steps needs a positive integer");
                return 2;
            }
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (parse_int(argv[++i], &warmup) != 0 || warmup < 0) {
                fail_usage("--warmup needs a non-negative integer");
                return 2;
            }
        } else {
            fail_usage("unknown or incomplete option");
            return 2;
        }
    }

    PalModel *model = pal_model_load(model_path);
    if (!model) {
        fprintf(stderr, "error: %s\n", pal_last_error());
        return 1;
    }
    int rc = 1;
    int *tokens = NULL;
    int ntokens = 0;
    PalState *state = NULL;
    float *logits = NULL;
    FILE *out = NULL;
    int *generated = NULL;

    if (strcmp(cmd, "info") == 0) {
        if (tokens_arg || out_path || state_in || state_out || has_max_new || steps || warmup) {
            fail_usage("info takes no options");
            goto cleanup;
        }
        rc = cmd_info(model) == 0 ? 0 : 1;
        goto cleanup;
    }

    if (!tokens_arg) {
        fail_usage("--tokens is required");
        goto cleanup;
    }
    if (parse_tokens(tokens_arg, &tokens, &ntokens) != 0) {
        fail_usage("invalid --tokens (expected comma-separated non-negative ints)");
        goto cleanup;
    }
    int V = pal_model_vocab_size(model);

    if (strcmp(cmd, "logits") == 0) {
        if (!out_path) {
            fail_usage("logits requires --out FILE");
            goto cleanup;
        }
        state = state_from_arg(model, state_in);
        if (!state) {
            fprintf(stderr, "error: %s\n", pal_last_error());
            goto cleanup;
        }
        logits = (float *)malloc((size_t)V * sizeof(float));
        if (!logits) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        out = fopen(out_path, "wb");
        if (!out) {
            fprintf(stderr, "error: cannot open %s: %s\n", out_path, strerror(errno));
            goto cleanup;
        }
        for (int i = 0; i < ntokens; i++) {
            if (pal_step(model, state, tokens[i], logits) != 0) {
                fprintf(stderr, "error: %s\n", pal_last_error());
                goto cleanup;
            }
            if (fwrite(logits, sizeof(float), (size_t)V, out) != (size_t)V) {
                fprintf(stderr, "error: failed writing logits\n");
                goto cleanup;
            }
        }
        if (fclose(out) != 0) {
            out = NULL;
            fprintf(stderr, "error: failed closing logits output\n");
            goto cleanup;
        }
        out = NULL;
        if (state_out && pal_state_save(model, state, state_out) != 0) {
            fprintf(stderr, "error: %s\n", pal_last_error());
            goto cleanup;
        }
        rc = 0;
    } else if (strcmp(cmd, "generate") == 0) {
        if (!has_max_new) {
            fail_usage("generate requires --max-new N");
            goto cleanup;
        }
        state = state_from_arg(model, state_in);
        if (!state) {
            fprintf(stderr, "error: %s\n", pal_last_error());
            goto cleanup;
        }
        logits = (float *)malloc((size_t)V * sizeof(float));
        generated = (int *)malloc((size_t)(ntokens + max_new) * sizeof(int));
        if (!logits || !generated) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        for (int i = 0; i < ntokens; i++) {
            if (pal_step(model, state, tokens[i], logits) != 0) {
                fprintf(stderr, "error: %s\n", pal_last_error());
                goto cleanup;
            }
            generated[i] = tokens[i];
        }
        int total = ntokens;
        for (int i = 0; i < max_new; i++) {
            int next = pal_argmax(logits, V);
            if (next < 0) {
                fprintf(stderr, "error: empty logits\n");
                goto cleanup;
            }
            generated[total++] = next;
            if (pal_step(model, state, next, logits) != 0) {
                fprintf(stderr, "error: %s\n", pal_last_error());
                goto cleanup;
            }
        }
        out = out_path ? fopen(out_path, "w") : stdout;
        if (!out) {
            fprintf(stderr, "error: cannot open %s: %s\n", out_path, strerror(errno));
            goto cleanup;
        }
        for (int i = 0; i < total; i++) {
            if (fprintf(out, "%s%d", i ? "," : "", generated[i]) < 0) {
                fprintf(stderr, "error: failed writing tokens\n");
                if (out != stdout) fclose(out);
                out = NULL;
                goto cleanup;
            }
        }
        if (fprintf(out, "\n") < 0) {
            fprintf(stderr, "error: failed writing tokens\n");
            if (out != stdout) fclose(out);
            out = NULL;
            goto cleanup;
        }
        if (out != stdout) {
            if (fclose(out) != 0) {
                out = NULL;
                fprintf(stderr, "error: failed closing token output\n");
                goto cleanup;
            }
            out = NULL;
        }
        if (state_out && pal_state_save(model, state, state_out) != 0) {
            fprintf(stderr, "error: %s\n", pal_last_error());
            goto cleanup;
        }
        rc = 0;
    } else if (strcmp(cmd, "bench") == 0) {
        if (steps < 1) {
            fail_usage("bench requires --steps N");
            goto cleanup;
        }
        state = pal_state_new(model);
        if (!state) {
            fprintf(stderr, "error: %s\n", pal_last_error());
            goto cleanup;
        }
        logits = (float *)malloc((size_t)V * sizeof(float));
        if (!logits) {
            fprintf(stderr, "error: out of memory\n");
            goto cleanup;
        }
        for (int i = 0; i < warmup; i++) {
            if (pal_step(model, state, tokens[i % ntokens], logits) != 0) {
                fprintf(stderr, "error: %s\n", pal_last_error());
                goto cleanup;
            }
        }
        struct timespec t0, t1;
        if (timespec_get(&t0, TIME_UTC) == 0) {
            fprintf(stderr, "error: timing unavailable\n");
            goto cleanup;
        }
        for (int i = 0; i < steps; i++) {
            if (pal_step(model, state, tokens[i % ntokens], logits) != 0) {
                fprintf(stderr, "error: %s\n", pal_last_error());
                goto cleanup;
            }
        }
        if (timespec_get(&t1, TIME_UTC) == 0) {
            fprintf(stderr, "error: timing unavailable\n");
            goto cleanup;
        }
        double sec = (double)(t1.tv_sec - t0.tv_sec) +
                     ((double)t1.tv_nsec - (double)t0.tv_nsec) * 1e-9;
        double tps = sec > 0.0 ? (double)steps / sec : 0.0;
        printf("steps=%d seconds=%.6f tokens_per_second=%.2f state_bytes=%zu\n",
               steps, sec, tps, pal_state_memory_bytes(state));
        rc = 0;
    } else {
        fail_usage("unknown command");
    }

cleanup:
    if (out && out != stdout) fclose(out);
    free(generated);
    free(logits);
    if (state) pal_state_free(state);
    free(tokens);
    pal_model_free(model);
    return rc;
}
