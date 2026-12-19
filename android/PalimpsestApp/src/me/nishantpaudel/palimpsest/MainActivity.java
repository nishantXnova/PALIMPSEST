package me.nishantpaudel.palimpsest;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Palimpsest on-device demo: runs the bundled 463,892-parameter byte-level
 * TinyStories model through the dependency-free C11 runtime (JNI, no Python,
 * no PyTorch, no ML framework on the device).
 *
 * UI is built in code on purpose: the APK has no AndroidX/support-library
 * dependencies, so the whole app is this class + Pal.java + libpalimpsest.so
 * + one 0.49 MB int8 model asset.
 */
public class MainActivity extends Activity {
    private static final int BG = 0xFF0A0C0A;
    private static final int CARD = 0xFF131712;
    private static final int CARD2 = 0xFF192018;
    private static final int BORDER = 0xFF2B3327;
    private static final int ACCENT = 0xFFC8FF3D;
    private static final int ACCENT_SOFT = 0x26C8FF3D;
    private static final int TEXT = 0xFFEDEFE6;
    private static final int MUTED = 0xFF87907E;

    private static final String TAG = "PalBench";
    private static final String ASSET = "model-int8.plm";
    private static final String TEASER =
            "Tap GENERATE. A fixed 33 KiB state is all the model remembers — at token 1 or token 1,000,000.";
    private static final int[] BENCH_TOKENS = {1, 2, 3, 4, 5, 6, 7, 8};

    private final ExecutorService exec = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private long model;
    private long state;
    private int quantMode = Pal.QUANT_EXACT;
    private int threads = 1;
    private boolean busy;
    private boolean pendingBench;
    private boolean destroyed;

    private TextView chipState;
    private TextView chipParams;
    private TextView chipThreads;
    private TextView chipKernel;
    private TextView chipQuant;
    private TextView chipResident;
    private TextView output;
    private TextView runStats;
    private TextView benchTable;
    private TextView modelLine;
    private EditText prompt;
    private Button genBtn;
    private Button benchBtn;
    private Button clrBtn;
    private final TextView[] threadChips = new TextView[4];
    private final TextView[] quantChips = new TextView[3];
    private static final int[] THREAD_CHOICES = {1, 2, 4, 8};
    private static final int[] QUANT_CHOICES = {Pal.QUANT_EXACT, Pal.QUANT_DEQUANT, Pal.QUANT_FAST};

    // ------------------------------------------------------------------ util

    private int dp(float v) {
        return Math.max(1, Math.round(v * getResources().getDisplayMetrics().density));
    }

    private float sp(float v) {
        return TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v,
                getResources().getDisplayMetrics());
    }

    private GradientDrawable pill(int fill, int stroke, float radiusDp, int strokeDp) {
        GradientDrawable g = new GradientDrawable();
        g.setShape(GradientDrawable.RECTANGLE);
        g.setColor(fill);
        g.setCornerRadius(dp(radiusDp));
        if (strokeDp > 0) g.setStroke(dp(strokeDp), stroke);
        return g;
    }

    private TextView makeText(String s, float sizeSp, int color, boolean mono, boolean bold) {
        TextView tv = new TextView(this);
        tv.setText(s);
        tv.setTextSize(sizeSp);
        tv.setTextColor(color);
        tv.setIncludeFontPadding(false);
        Typeface tf = mono ? Typeface.MONOSPACE : Typeface.DEFAULT;
        if (bold) tf = Typeface.create(tf, Typeface.BOLD);
        tv.setTypeface(tf);
        return tv;
    }

    private TextView makeChip(String s) {
        TextView tv = makeText(s, 8.6f, MUTED, true, false);
        tv.setGravity(Gravity.CENTER);
        tv.setSingleLine(true);
        tv.setPadding(dp(4), dp(5), dp(4), dp(5));
        return tv;
    }

    private void styleChip(TextView tv, boolean selected) {
        tv.setBackground(pill(selected ? ACCENT_SOFT : CARD, selected ? ACCENT : BORDER, 8, 1));
        tv.setTextColor(selected ? ACCENT : MUTED);
    }

    private LinearLayout row(View... children) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setBaselineAligned(false);
        for (int i = 0; i < children.length; i++) {
            View c = children[i];
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0,
                    LinearLayout.LayoutParams.WRAP_CONTENT);
            lp.weight = (Float) c.getTag() instanceof Float ? (Float) c.getTag() : 1f;
            if (i > 0) lp.leftMargin = dp(5);
            row.addView(c, lp);
        }
        return row;
    }

    private LinearLayout.LayoutParams matchWrap(int topDp) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        if (topDp > 0) lp.topMargin = dp(topDp);
        return lp;
    }

    private TextView sectionLabel(String s) {
        TextView tv = makeText(s, 8f, MUTED, false, true);
        tv.setLetterSpacing(0.18f);
        return tv;
    }

    // -------------------------------------------------------------------- UI

    private View buildUi() {
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(BG);
        scroll.setFillViewport(true);
        scroll.setVerticalScrollBarEnabled(false);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(11), dp(12), dp(11), dp(16));
        root.setBackgroundColor(BG);
        scroll.addView(root, new ScrollView.LayoutParams(
                ScrollView.LayoutParams.MATCH_PARENT, ScrollView.LayoutParams.WRAP_CONTENT));

        // Header
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.BOTTOM);
        TextView title = makeText("PALIMPSEST", 17f, ACCENT, false, true);
        title.setLetterSpacing(0.14f);
        TextView ver = makeText("v1.0", 8.5f, MUTED, true, false);
        TextView titleHolder = new TextView(this);
        titleHolder.setText("");
        LinearLayout titleBox = new LinearLayout(this);
        titleBox.setOrientation(LinearLayout.HORIZONTAL);
        titleBox.setGravity(Gravity.CENTER_VERTICAL);
        titleBox.addView(title, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        titleBox.addView(ver);
        header.addView(titleBox, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(header);

        TextView sub = makeText("fixed-state LM  ·  native C11  ·  no Python, no PyTorch", 8.6f, MUTED, true, false);
        sub.setPadding(0, dp(2), 0, 0);
        root.addView(sub);

        // Chips row 1: state, params, threads
        chipState = makeChip("…");
        chipParams = makeChip("…");
        chipThreads = makeChip(threads + " thr");
        root.addView(row(chipState, chipParams, chipThreads), matchWrap(9));

        // Chips row 2: kernel, quant, resident
        chipKernel = makeChip("…");
        chipQuant = makeChip("…");
        chipResident = makeChip("…");
        root.addView(row(chipKernel, chipQuant, chipResident), matchWrap(5));

        // Prompt
        prompt = new EditText(this);
        prompt.setHint("Once upon a time");
        prompt.setHintTextColor(MUTED);
        prompt.setTextColor(TEXT);
        prompt.setTextSize(12.5f);
        prompt.setTypeface(Typeface.MONOSPACE);
        prompt.setSingleLine(true);
        prompt.setImeOptions(EditorInfo.IME_ACTION_GO);
        prompt.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        prompt.setBackground(pill(CARD2, BORDER, 9, 1));
        prompt.setPadding(dp(10), dp(9), dp(10), dp(9));
        prompt.setTextSize(12.5f);
        prompt.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_GO) {
                startGenerate();
                return true;
            }
            return false;
        });
        root.addView(prompt, matchWrap(9));

        // Buttons
        genBtn = makeButton("GENERATE", true, ACCENT, BG);
        genBtn.setTag(1.5f);
        benchBtn = makeButton("BENCH", false, TEXT, ACCENT);
        benchBtn.setTag(1.0f);
        clrBtn = makeButton("CLR", false, MUTED, TEXT);
        clrBtn.setTag(0.62f);
        genBtn.setOnClickListener(v -> startGenerate());
        benchBtn.setOnClickListener(v -> startBenchAll());
        clrBtn.setOnClickListener(v -> startClear());
        root.addView(row(genBtn, benchBtn, clrBtn), matchWrap(7));

        // Output card
        output = makeText(TEASER, 11.5f, TEXT, true, false);
        output.setLineSpacing(dp(2), 1.12f);
        output.setTextIsSelectable(true);
        output.setBackground(pill(CARD, BORDER, 10, 1));
        output.setPadding(dp(10), dp(9), dp(10), dp(9));
        output.setMinHeight(dp(92));
        root.addView(output, matchWrap(9));

        runStats = makeText("", 9f, ACCENT, true, false);
        runStats.setPadding(dp(2), dp(5), dp(2), 0);
        root.addView(runStats, matchWrap(0));

        // Thread controls
        root.addView(sectionLabel("THREADS"), matchWrap(11));
        for (int i = 0; i < THREAD_CHOICES.length; i++) {
            final int n = THREAD_CHOICES[i];
            TextView c = makeChip(n + " thr");
            c.setOnClickListener(v -> selectThreads(n));
            threadChips[i] = c;
        }
        root.addView(row(threadChips), matchWrap(4));

        // Quant mode controls
        root.addView(sectionLabel("QUANT MODE"), matchWrap(9));
        String[] modeNames = {"exact", "dequant", "fast"};
        for (int i = 0; i < QUANT_CHOICES.length; i++) {
            final int m = QUANT_CHOICES[i];
            TextView c = makeChip(modeNames[i]);
            c.setOnClickListener(v -> selectQuant(m));
            quantChips[i] = c;
        }
        root.addView(row(quantChips), matchWrap(4));

        // Bench table
        benchTable = makeText("", 9.4f, MUTED, true, false);
        benchTable.setLineSpacing(dp(3), 1.1f);
        benchTable.setPadding(dp(2), dp(7), dp(2), 0);
        root.addView(benchTable, matchWrap(0));

        // Model info line + footer
        modelLine = makeText("loading model…", 8.4f, MUTED, true, false);
        modelLine.setPadding(dp(2), dp(9), dp(2), 0);
        root.addView(modelLine, matchWrap(0));

        TextView footer = makeText("Apache-2.0 · Nishant Paudel · palimpsest.nishantpaudel.me", 7.8f, MUTED, true, false);
        footer.setPadding(dp(2), dp(3), dp(2), 0);
        root.addView(footer, matchWrap(0));

        updateThreadChips();
        updateQuantChips();
        setBusyUi(false);
        return scroll;
    }

    private Button makeButton(String label, boolean filled, int textColor, int strokeOrFill) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextSize(9.6f);
        b.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        b.setLetterSpacing(0.09f);
        b.setTextColor(textColor);
        b.setStateListAnimator(null);
        b.setPadding(dp(4), dp(8), dp(4), dp(8));
        b.setMinHeight(0);
        b.setMinWidth(0);
        b.setMinimumHeight(0);
        b.setMinimumWidth(0);
        b.setGravity(Gravity.CENTER);
        if (filled) {
            b.setBackground(pill(strokeOrFill, 0, 9, 0));
        } else {
            b.setBackground(pill(CARD, strokeOrFill, 9, 1));
        }
        return b;
    }

    private void updateThreadChips() {
        for (int i = 0; i < THREAD_CHOICES.length; i++) {
            boolean sel = THREAD_CHOICES[i] == threads;
            styleChip(threadChips[i], sel);
            threadChips[i].setText(THREAD_CHOICES[i] + " thr");
        }
        if (chipThreads != null) chipThreads.setText(threads + (threads == 1 ? " thread" : " threads"));
    }

    private void updateQuantChips() {
        for (int i = 0; i < QUANT_CHOICES.length; i++) {
            boolean sel = QUANT_CHOICES[i] == quantMode;
            boolean supported = QUANT_CHOICES[i] != Pal.QUANT_FAST
                    || (Pal.cpuFeatures() & Pal.CPU_DOTPROD) != 0;
            styleChip(quantChips[i], sel);
            quantChips[i].setAlpha(supported ? 1f : 0.38f);
        }
        if (chipQuant != null) chipQuant.setText(Pal.quantModeName(quantMode));
    }

    private void setBusyUi(boolean isBusy) {
        genBtn.setEnabled(!isBusy);
        benchBtn.setEnabled(!isBusy);
        clrBtn.setEnabled(!isBusy);
        genBtn.setAlpha(isBusy ? 0.45f : 1f);
        benchBtn.setAlpha(isBusy ? 0.45f : 1f);
        clrBtn.setAlpha(isBusy ? 0.45f : 1f);
        genBtn.setText(isBusy ? "RUNNING…" : "GENERATE");
    }

    // ----------------------------------------------------------------- model

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setStatusBarColor(BG);
        getWindow().setNavigationBarColor(BG);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        SharedPreferences prefs = getSharedPreferences("pal", MODE_PRIVATE);
        threads = prefs.getInt("threads", 1);
        int wantQuant = prefs.getInt("quant", defaultQuant());
        Intent launch = getIntent();
        if (launch != null) {
            // Optional launch overrides (used by adb benchmark automation):
            //   --ei threads N   --es quant exact|dequant|fast
            if (launch.hasExtra("threads")) {
                threads = Math.max(1, Math.min(16, launch.getIntExtra("threads", threads)));
            }
            if (launch.hasExtra("quant")) {
                String q = launch.getStringExtra("quant");
                if ("exact".equals(q)) wantQuant = Pal.QUANT_EXACT;
                else if ("dequant".equals(q)) wantQuant = Pal.QUANT_DEQUANT;
                else if ("fast".equals(q)) wantQuant = Pal.QUANT_FAST;
            }
        }
        // Clamp to the CPUs this process may actually use; native returns the
        // effective count so the UI and benchmark labels match reality.
        threads = Math.max(1, Pal.setThreads(threads));
        setContentView(buildUi());
        updateThreadChips();

        pendingBench = launch != null && launch.getBooleanExtra("bench", false);
        final int mode = wantQuant;
        exec.execute(() -> loadModelBlocking(mode));
    }

    private int defaultQuant() {
        return (Pal.cpuFeatures() & Pal.CPU_DOTPROD) != 0 ? Pal.QUANT_FAST : Pal.QUANT_EXACT;
    }

    private void copyAssetIfNeeded() throws Exception {
        File dst = new File(getFilesDir(), ASSET);
        try (InputStream in = getAssets().open(ASSET)) {
            if (dst.exists() && dst.length() == 490856L) return;
            try (OutputStream out = new FileOutputStream(dst)) {
                byte[] buf = new byte[16384];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            }
        }
    }

    /** Runs on the worker executor. */
    private void loadModelBlocking(int wantMode) {
        try {
            copyAssetIfNeeded();
            File f = new File(getFilesDir(), ASSET);
            int mode = wantMode;
            if (mode == Pal.QUANT_FAST && (Pal.cpuFeatures() & Pal.CPU_DOTPROD) == 0) {
                mode = Pal.QUANT_EXACT;
            }
            long m = Pal.modelLoad(f.getAbsolutePath(), mode);
            if (m == 0 && mode != Pal.QUANT_EXACT) {
                Log.w(TAG, "mode " + Pal.quantModeName(mode) + " failed (" + Pal.lastError() + "), falling back to exact");
                mode = Pal.QUANT_EXACT;
                m = Pal.modelLoad(f.getAbsolutePath(), mode);
            }
            if (m == 0) {
                final String err = Pal.lastError();
                Log.e(TAG, "MODEL_LOAD_FAILED " + err);
                ui.post(() -> {
                    modelLine.setText("model load failed: " + err);
                    output.setText("Could not load the bundled model.\n" + err);
                });
                return;
            }
            long s = Pal.stateNew(m);
            if (s == 0) {
                final String err = Pal.lastError();
                Pal.modelFree(m);
                ui.post(() -> modelLine.setText("state alloc failed: " + err));
                return;
            }
            final long oldModel = model;
            final long oldState = state;
            model = m;
            state = s;
            quantMode = mode;
            long[] info = new long[8];
            Pal.modelInfo(m, info);
            Pal.setThreads(threads);
            Log.i(TAG, String.format(Locale.US,
                    "MODEL params=%d state_bytes=%d resident_bytes=%d layers=%d d_model=%d quant=%s kernel=%s threads=%d",
                    info[1], info[2], info[3], info[4], info[5],
                    Pal.quantModeName(quantMode), Pal.kernelName(), threads));
            final long[] finfo = info;
            ui.post(() -> {
                updateModelUi(finfo);
                updateQuantChips();
                runStats.setText("");
                if (destroyed) return;
                if (pendingBench) {
                    pendingBench = false;
                    startBenchAll();
                }
            });
            exec.execute(() -> {
                if (oldState != 0) Pal.stateFree(oldState);
                if (oldModel != 0) Pal.modelFree(oldModel);
            });
            getSharedPreferences("pal", MODE_PRIVATE).edit().putInt("quant", mode).apply();
        } catch (Throwable t) {
            Log.e(TAG, "load failed", t);
            ui.post(() -> modelLine.setText("load failed: " + t));
        }
    }

    private static String fmtBytes(long b) {
        if (b < 1024) return b + " B";
        if (b < 1024L * 1024L) {
            String s = String.format(Locale.US, "%.1f", b / 1024.0);
            if (s.endsWith(".0")) s = s.substring(0, s.length() - 2);
            return s + " KiB";
        }
        return String.format(Locale.US, "%.2f MB", b / (1024.0 * 1024.0));
    }

    private void updateModelUi(long[] info) {
        chipState.setText(fmtBytes(info[2]) + " state");
        chipParams.setText(String.format(Locale.US, "%,d params", info[1]));
        chipKernel.setText(Pal.kernelName());
        chipQuant.setText(Pal.quantModeName(quantMode));
        chipResident.setText(fmtBytes(info[3]) + " RAM");
        chipThreads.setText(threads + (threads == 1 ? " thread" : " threads"));
        String rule = info[7] == 0 ? "hebbian" : (info[7] == 1 ? "delta" : "gated-delta");
        modelLine.setText(String.format(Locale.US,
                "d_model %d · %d layers · %s · %s · %s resident · SIMD %s",
                info[5], info[4], rule, Pal.quantModeName(quantMode),
                fmtBytes(info[3]), Pal.kernelName()));
    }

    // -------------------------------------------------------------- controls

    private void selectThreads(int n) {
        if (busy) return;
        threads = Math.max(1, Pal.setThreads(n));
        updateThreadChips();
        getSharedPreferences("pal", MODE_PRIVATE).edit().putInt("threads", threads).apply();
        Log.i(TAG, "THREADS " + threads);
    }

    private void selectQuant(int mode) {
        if (busy || mode == quantMode) return;
        if (mode == Pal.QUANT_FAST && (Pal.cpuFeatures() & Pal.CPU_DOTPROD) == 0) {
            runStats.setText("fast int8 needs AVX2 or NEON dot-product on this device");
            return;
        }
        busy = true;
        setBusyUi(true);
        quantMode = mode;
        updateQuantChips();
        exec.execute(() -> {
            loadModelBlocking(mode);
            ui.post(() -> {
                busy = false;
                setBusyUi(false);
            });
        });
    }

    private void startGenerate() {
        if (busy || model == 0 || state == 0) return;
        busy = true;
        setBusyUi(true);
        String p = prompt.getText().toString();
        if (p.isEmpty()) p = "Once upon a time";
        final String promptText = p;
        final byte[] pbytes = p.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        final int thr = threads;
        final int qm = quantMode;
        final long seed = System.nanoTime() | 1L;
        exec.execute(() -> {
            try {
                Pal.stateReset(state);
                float[] st = new float[6];
                long t0 = System.nanoTime();
                byte[] out = Pal.generate(model, state, pbytes, 240, 0.8f, 40, 0.95f, seed, thr, st);
                double wallMs = (System.nanoTime() - t0) / 1e6;
                if (out == null) {
                    final String err = Pal.lastError();
                    Log.e(TAG, "GEN_FAILED " + err);
                    ui.post(() -> runStats.setText("generate failed: " + err));
                    return;
                }
                final String text = promptText.trim() + " " + cleanBytes(out);
                final String stats = String.format(Locale.US,
                        "%,.0f tok/s · %d tok in %,.0f ms · %s state · pos %,d",
                        st[2], (int) st[0], wallMs, fmtBytes((long) st[4]), (int) st[3]);
                Log.i(TAG, String.format(Locale.US,
                        "GEN quant=%s kernel=%s threads=%d toks=%d wall_ms=%.1f tok_s=%.1f state_bytes=%d",
                        Pal.quantModeName(qm), Pal.kernelName(), thr, (int) st[0], wallMs, st[2],
                        (long) st[4]));
                ui.post(() -> {
                    output.setText(text);
                    runStats.setText(stats);
                });
            } catch (Throwable t) {
                Log.e(TAG, "generate", t);
                ui.post(() -> runStats.setText("generate error: " + t));
            } finally {
                ui.post(() -> {
                    busy = false;
                    setBusyUi(false);
                });
            }
        });
    }

    private void startBenchAll() {
        if (busy || model == 0 || state == 0) return;
        busy = true;
        setBusyUi(true);
        benchTable.setText("running benchmark…");
        runStats.setText("");
        final int qm = quantMode;
        final int cur = threads;
        exec.execute(() -> {
            int[] choices = new int[]{1, 2, cur};
            Arrays.sort(choices);
            int unique = 0;
            int[] list = new int[3];
            for (int c : choices) {
                if (unique == 0 || list[unique - 1] != c) list[unique++] = c;
            }
            StringBuilder sb = new StringBuilder();
            try {
                long[] info = new long[8];
                Pal.modelInfo(model, info);
                for (int i = 0; i < unique; i++) {
                    int t = list[i];
                    double[] runs = new double[3];
                    int steps = 0;
                    float[] r = null;
                    for (int k = 0; k < 3; k++) {
                        if (k == 0) {
                            // Calibrate: size each timed run to roughly 0.4 s so a
                            // slow thread setting cannot stall the UI for minutes.
                            float[] probe = Pal.bench(model, state, BENCH_TOKENS, 128, 64, t);
                            if (probe == null) throw new IllegalStateException("bench failed: " + Pal.lastError());
                            r = probe;
                            steps = (int) Math.max(64, Math.min(1500, probe[0] * 0.4));
                        }
                        r = Pal.bench(model, state, BENCH_TOKENS, steps, 64, t);
                        if (r == null) throw new IllegalStateException("bench failed: " + Pal.lastError());
                        runs[k] = r[0];
                    }
                    double[] sorted = runs.clone();
                    Arrays.sort(sorted);
                    double median = sorted[1];
                    Log.i(TAG, String.format(Locale.US,
                            "BENCH quant=%s kernel=%s threads=%d steps=%d warmup=64 median_tok_s=%.1f runs=%.1f,%.1f,%.1f state_bytes=%d resident_bytes=%d",
                            Pal.quantModeName(qm), Pal.kernelName(), t, steps, median,
                            runs[0], runs[1], runs[2], (long) r[2], (long) r[3]));
                    sb.append(String.format(Locale.US, "%d thr │ %,8.0f tok/s  (%,.0f / %,.0f / %,.0f)\n",
                            t, median, runs[0], runs[1], runs[2]));
                    final String curText = sb.toString();
                    ui.post(() -> benchTable.setText(curText));
                }
                Pal.setThreads(cur);
                Log.i(TAG, String.format(Locale.US,
                        "BENCH_DONE quant=%s kernel=%s params=%d state_bytes=%d resident_bytes=%d",
                        Pal.quantModeName(qm), Pal.kernelName(), info[1], info[2], info[3]));
                ui.post(() -> runStats.setText("bench done · " + Pal.quantModeName(qm) + " · " + Pal.kernelName()
                        + " · " + fmtBytes(info[2]) + " state"));
            } catch (Throwable t) {
                Log.e(TAG, "bench", t);
                ui.post(() -> runStats.setText("bench error: " + t));
            } finally {
                ui.post(() -> {
                    busy = false;
                    setBusyUi(false);
                });
            }
        });
    }

    private void startClear() {
        if (busy || state == 0) return;
        busy = true;
        setBusyUi(true);
        exec.execute(() -> {
            Pal.stateReset(state);
            ui.post(() -> {
                output.setText(TEASER);
                runStats.setText("state cleared · position 0");
                benchTable.setText("");
                busy = false;
                setBusyUi(false);
            });
        });
    }

    private static String cleanBytes(byte[] out) {
        String s = new String(out, java.nio.charset.StandardCharsets.UTF_8);
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\n' || c == '\t') sb.append(' ');
            else if (c < 32 || c == 0xFFFD) sb.append(c == 0xFFFD ? ' ' : ' ');
            else sb.append(c);
        }
        return sb.toString();
    }

    // ---------------------------------------------------------------- wiring

    @Override
    protected void onDestroy() {
        destroyed = true;
        super.onDestroy();
        exec.execute(() -> {
            if (state != 0) {
                Pal.stateFree(state);
                state = 0;
            }
            if (model != 0) {
                Pal.modelFree(model);
                model = 0;
            }
            Pal.shutdown();
        });
        exec.shutdown();
    }
}
