/*
 * JNI bridge for the Palimpsest native C11 runtime on Android.
 *
 * Keeps the runtime dependency-free: this file is the only Android-aware
 * code, and it only translates Java calls into the palimpsest.h C API plus
 * a small amount of buffer/clock bookkeeping.  It is linked into
 * libpalimpsest.so together with palimpsest.c for arm64-v8a (NEON + SDOT
 * when the CPU reports it) and x86_64 (AVX2 when compiled with -mavx2).
 *
 * Package: me.nishantpaudel.palimpsest   Class: Pal
 * License: Apache-2.0, Copyright 2026 Nishant Paudel.
 */
#include "palimpsest.h"

#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static PalModel *pal_j_model(jlong h) { return (PalModel *)(intptr_t)h; }
static PalState *pal_j_state(jlong h) { return (PalState *)(intptr_t)h; }

static double pal_j_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void pal_j_throw(JNIEnv *env, const char *msg) {
    jclass ex = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (ex) (*env)->ThrowNew(env, ex, msg ? msg : "palimpsest error");
}

#define PAL_JFN(name) Java_me_nishantpaudel_palimpsest_Pal_##name

JNIEXPORT jstring JNICALL PAL_JFN(kernelName)(JNIEnv *env, jclass cls) {
    (void)cls;
    return (*env)->NewStringUTF(env, pal_kernel_name());
}

JNIEXPORT jint JNICALL PAL_JFN(cpuFeatures)(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)pal_cpu_features();
}

JNIEXPORT jstring JNICALL PAL_JFN(quantModeName)(JNIEnv *env, jclass cls, jint mode) {
    (void)cls;
    return (*env)->NewStringUTF(env, pal_quant_mode_name((int)mode));
}

JNIEXPORT jint JNICALL PAL_JFN(setThreads)(JNIEnv *env, jclass cls, jint n) {
    (void)env;
    (void)cls;
    return (jint)pal_set_threads((int)n);
}

JNIEXPORT jint JNICALL PAL_JFN(getThreads)(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return (jint)pal_get_threads();
}

JNIEXPORT void JNICALL PAL_JFN(shutdown)(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    pal_shutdown();
}

JNIEXPORT jstring JNICALL PAL_JFN(lastError)(JNIEnv *env, jclass cls) {
    (void)cls;
    return (*env)->NewStringUTF(env, pal_last_error());
}

/* Load a PALMDL1 model.  quantMode: 0 exact, 1 dequant, 2 fast. */
JNIEXPORT jlong JNICALL PAL_JFN(modelLoad)(JNIEnv *env, jclass cls, jstring path,
                                           jint quantMode) {
    (void)cls;
    if (!path) return 0;
    const char *cpath = (*env)->GetStringUTFChars(env, path, NULL);
    if (!cpath) return 0;
    PalModel *model = pal_model_load(cpath);
    (*env)->ReleaseStringUTFChars(env, path, cpath);
    if (!model) return 0;
    if (quantMode >= 0) {
        if (pal_model_set_quant_mode(model, (int)quantMode) != 0) {
            pal_model_free(model);
            return 0;
        }
    }
    return (jlong)(intptr_t)model;
}

JNIEXPORT void JNICALL PAL_JFN(modelFree)(JNIEnv *env, jclass cls, jlong h) {
    (void)env;
    (void)cls;
    pal_model_free(pal_j_model(h));
}

/* out = {vocab, params, state_bytes, resident_bytes, n_layer, d_model, quant_mode, rule} */
JNIEXPORT void JNICALL PAL_JFN(modelInfo)(JNIEnv *env, jclass cls, jlong h,
                                          jlongArray out) {
    (void)cls;
    const PalModel *m = pal_j_model(h);
    if (!m || !out) return;
    jlong v[8];
    v[0] = (jlong)pal_model_vocab_size(m);
    v[1] = (jlong)pal_model_param_count(m);
    v[2] = (jlong)pal_model_state_bytes(m);
    v[3] = (jlong)pal_model_resident_bytes(m);
    v[4] = (jlong)pal_model_n_layer(m);
    v[5] = (jlong)pal_model_d_model(m);
    v[6] = (jlong)pal_model_quant_mode(m);
    const char *rule = pal_model_rule_name(m);
    v[7] = (jlong)(rule[0] == 'h' ? 0 : (rule[0] == 'd' ? 1 : 2));
    (*env)->SetLongArrayRegion(env, out, 0, 8, v);
}

JNIEXPORT jlong JNICALL PAL_JFN(stateNew)(JNIEnv *env, jclass cls, jlong h) {
    (void)env;
    (void)cls;
    PalState *s = pal_state_new(pal_j_model(h));
    return (jlong)(intptr_t)s;
}

JNIEXPORT void JNICALL PAL_JFN(stateFree)(JNIEnv *env, jclass cls, jlong s) {
    (void)env;
    (void)cls;
    pal_state_free(pal_j_state(s));
}

JNIEXPORT jint JNICALL PAL_JFN(stateReset)(JNIEnv *env, jclass cls, jlong s) {
    (void)env;
    (void)cls;
    return (jint)pal_state_reset(pal_j_state(s));
}

JNIEXPORT jlong JNICALL PAL_JFN(statePosition)(JNIEnv *env, jclass cls, jlong s) {
    (void)env;
    (void)cls;
    return (jlong)pal_state_position(pal_j_state(s));
}

/* Tokenize UTF-8 bytes as ids 0..255 (the bundled model is byte-level). */
JNIEXPORT jintArray JNICALL PAL_JFN(tokenizeBytes)(JNIEnv *env, jclass cls,
                                                   jbyteArray bytes, jint vocab) {
    (void)cls;
    if (!bytes) return NULL;
    jsize n = (*env)->GetArrayLength(env, bytes);
    jintArray out = (*env)->NewIntArray(env, n);
    if (!out) return NULL;
    jbyte *b = (*env)->GetByteArrayElements(env, bytes, NULL);
    if (n > 0 && !b) return NULL;
    for (jsize i = 0; i < n; i++) {
        int id = (int)((unsigned char)b[i]) & 0xFF;
        if (id >= (int)vocab) id = (int)vocab - 1;
        jint v = id;
        (*env)->SetIntArrayRegion(env, out, i, 1, &v);
    }
    (*env)->ReleaseByteArrayElements(env, bytes, b, JNI_ABORT);
    return out;
}

/*
 * Generate from prompt bytes.  Returns the generated bytes (UTF-8/raw, one
 * byte per token) and fills stats = {tokens, elapsed_ms, tokens_per_sec,
 * state_position, state_bytes, resident_bytes}.
 */
JNIEXPORT jbyteArray JNICALL PAL_JFN(generate)(
    JNIEnv *env, jclass cls, jlong model_h, jlong state_h, jbyteArray prompt,
    jint max_new, jfloat temperature, jint top_k, jfloat top_p, jlong seed,
    jint threads, jfloatArray stats_out) {
    (void)cls;
    const PalModel *model = pal_j_model(model_h);
    PalState *state = pal_j_state(state_h);
    if (!model || !state || max_new <= 0) return NULL;
    if (threads > 0) pal_set_threads((int)threads);
    int vocab = pal_model_vocab_size(model);
    if (vocab <= 0 || vocab > 65536) {
        pal_j_throw(env, "unsupported vocab size");
        return NULL;
    }
    if (max_new > (1 << 20)) max_new = 1 << 20;
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    if (!logits) {
        pal_j_throw(env, "out of memory");
        return NULL;
    }
    int rc = 0;

    /* Consume the prompt bytes. */
    jsize plen = 0;
    jbyte *pb = NULL;
    if (prompt) {
        plen = (*env)->GetArrayLength(env, prompt);
        if (plen > 0) pb = (*env)->GetByteArrayElements(env, prompt, NULL);
    }
    for (jsize i = 0; i < plen && rc == 0; i++) {
        int id = (int)((unsigned char)pb[i]);
        if (id >= vocab) id = vocab - 1;
        rc = pal_step(model, state, id, logits);
    }
    if (pb) (*env)->ReleaseByteArrayElements(env, prompt, pb, JNI_ABORT);
    if (rc != 0) {
        free(logits);
        pal_j_throw(env, pal_last_error());
        return NULL;
    }

    jbyteArray result = (*env)->NewByteArray(env, max_new);
    if (!result) {
        free(logits);
        return NULL;
    }
    jbyte *out = (*env)->GetByteArrayElements(env, result, NULL);
    uint64_t rng = (uint64_t)seed;
    if (rng == 0) rng = 1;
    double tg0 = pal_j_now();
    int produced = 0;
    for (int i = 0; i < max_new && out; i++) {
        int next = pal_sample(logits, vocab, (float)temperature, (int)top_k,
                              (float)top_p, &rng);
        if (next < 0) {
            rc = -1;
            break;
        }
        out[i] = (jbyte)(unsigned char)(next & 0xFF);
        produced++;
        if (i + 1 < max_new) {
            if (pal_step(model, state, next, logits) != 0) {
                rc = -1;
                break;
            }
        }
    }
    double t1 = pal_j_now();
    if (out) (*env)->ReleaseByteArrayElements(env, result, out, 0);
    if (rc != 0) {
        (*env)->DeleteLocalRef(env, result);
        free(logits);
        pal_j_throw(env, pal_last_error());
        return NULL;
    }
    if (produced != (int)max_new) {
        jbyteArray trimmed = (*env)->NewByteArray(env, produced);
        if (trimmed) {
            jbyte *all = (*env)->GetByteArrayElements(env, result, NULL);
            if (all) {
                (*env)->SetByteArrayRegion(env, trimmed, 0, produced, all);
                (*env)->ReleaseByteArrayElements(env, result, all, JNI_ABORT);
            }
            (*env)->DeleteLocalRef(env, result);
            result = trimmed;
        }
    }
    if (stats_out) {
        double gen_sec = t1 - tg0;
        jfloat st[6];
        st[0] = (jfloat)produced;
        st[1] = (jfloat)((gen_sec) * 1000.0);
        st[2] = (jfloat)(gen_sec > 0.0 ? (double)produced / gen_sec : 0.0);
        st[3] = (jfloat)pal_state_position(state);
        st[4] = (jfloat)pal_model_state_bytes(model);
        st[5] = (jfloat)pal_model_resident_bytes(model);
        (*env)->SetFloatArrayRegion(env, stats_out, 0, 6, st);
    }
    free(logits);
    return result;
}

/*
 * Benchmark: warm up, then time `steps` pal_step calls cycling through
 * `tokens` on a reset state.  Returns {tok_per_sec, seconds, state_bytes,
 * resident_bytes}.
 */
JNIEXPORT jfloatArray JNICALL PAL_JFN(bench)(JNIEnv *env, jclass cls,
                                             jlong model_h, jlong state_h,
                                             jintArray tokens, jint steps,
                                             jint warmup, jint threads) {
    (void)cls;
    const PalModel *model = pal_j_model(model_h);
    PalState *state = pal_j_state(state_h);
    if (!model || !state || !tokens || steps <= 0) return NULL;
    if (threads > 0) pal_set_threads((int)threads);
    int vocab = pal_model_vocab_size(model);
    jsize ntok = (*env)->GetArrayLength(env, tokens);
    if (ntok <= 0) return NULL;
    jint *tok = (*env)->GetIntArrayElements(env, tokens, NULL);
    if (!tok) return NULL;
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    jfloatArray res = (*env)->NewFloatArray(env, 4);
    if (!logits || !res) {
        free(logits);
        (*env)->ReleaseIntArrayElements(env, tokens, tok, JNI_ABORT);
        return NULL;
    }
    pal_state_reset(state);
    int rc = 0;
    for (int i = 0; i < warmup && rc == 0; i++) {
        int id = (int)tok[i % ntok];
        if (id < 0 || id >= vocab) id = 0;
        rc = pal_step(model, state, id, logits);
    }
    double t0 = pal_j_now();
    for (int i = 0; i < steps && rc == 0; i++) {
        int id = (int)tok[i % ntok];
        if (id < 0 || id >= vocab) id = 0;
        rc = pal_step(model, state, id, logits);
    }
    double t1 = pal_j_now();
    (*env)->ReleaseIntArrayElements(env, tokens, tok, JNI_ABORT);
    free(logits);
    if (rc != 0) {
        (*env)->DeleteLocalRef(env, res);
        pal_j_throw(env, pal_last_error());
        return NULL;
    }
    double sec = t1 - t0;
    jfloat out[4];
    out[0] = (jfloat)(sec > 0.0 ? (double)steps / sec : 0.0);
    out[1] = (jfloat)sec;
    out[2] = (jfloat)pal_model_state_bytes(model);
    out[3] = (jfloat)pal_model_resident_bytes(model);
    (*env)->SetFloatArrayRegion(env, res, 0, 4, out);
    return res;
}
