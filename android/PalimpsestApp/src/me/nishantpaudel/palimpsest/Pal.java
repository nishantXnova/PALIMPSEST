package me.nishantpaudel.palimpsest;

/**
 * Java surface of the dependency-free C11 Palimpsest runtime.
 *
 * <p>The native library (libpalimpsest.so) contains palimpsest.c plus a small
 * JNI bridge; no inference code lives in Java.  Model files are PALMDL1
 * (portable, CRC32-checked, no pickle) and state is the fixed-size fast-weight
 * recurrent state: memory never grows with context length.
 */
public final class Pal {
    static {
        System.loadLibrary("palimpsest");
    }

    private Pal() {}

    /** Compute modes for int8 models. */
    public static final int QUANT_EXACT = 0;   /** widen int8 per multiply (default) */
    public static final int QUANT_DEQUANT = 1; /** widen once at load (more RAM, faster) */
    public static final int QUANT_FAST = 2;    /** int8 x int8 dot product (approximate) */

    /** Capability bits returned by {@link #cpuFeatures()}. */
    public static final int CPU_SIMD = 1;
    public static final int CPU_DOTPROD = 2;

    public static native String kernelName();
    public static native int cpuFeatures();
    public static native String quantModeName(int mode);
    public static native int setThreads(int threads);
    public static native int getThreads();
    public static native void shutdown();
    public static native String lastError();

    /** Load a PALMDL1 model. Returns 0 on failure (see {@link #lastError()}). */
    public static native long modelLoad(String path, int quantMode);
    public static native void modelFree(long model);

    /**
     * Fills out with {vocab, params, stateBytes, residentBytes, nLayer,
     * dModel, quantMode, rule} where rule is 0 hebbian, 1 delta, 2 gated-delta.
     */
    public static native void modelInfo(long model, long[] out);

    public static native long stateNew(long model);
    public static native void stateFree(long state);
    public static native int stateReset(long state);
    public static native long statePosition(long state);

    /** Byte-level tokenizer: each UTF-8 byte is a token id 0..255. */
    public static native int[] tokenizeBytes(byte[] bytes, int vocab);

    /**
     * Generate up to maxNew bytes from the prompt bytes (the prompt is consumed
     * into the state; decoding stops when maxNew tokens are produced).
     *
     * @param stats optional float[6]: produced, elapsedMs, tokensPerSec,
     *              statePosition, stateBytes, residentBytes
     */
    public static native byte[] generate(long model, long state, byte[] prompt,
                                         int maxNew, float temperature, int topK,
                                         float topP, long seed, int threads,
                                         float[] stats);

    /**
     * Time pal_step over fixed tokens on a reset state.
     *
     * @return {tokensPerSec, seconds, stateBytes, residentBytes}
     */
    public static native float[] bench(long model, long state, int[] tokens,
                                       int steps, int warmup, int threads);
}
