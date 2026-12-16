# Docs

- [Quickstart](QUICKSTART.md) — install, train, stream, GPU notes, and
  troubleshooting.
- [Model card](MODEL_CARD.md) - intended use, measured evidence, and limits.
- [Native CPU runtime](NATIVE_RUNTIME.md) - dependency-free C11 inference
  (Hebbian/delta/gated-delta, fp32/int8, scalar/AVX2/NEON, in-C byte
  tokenizer + sampler), zero-pickle `PALMDL1` / `PALSTS1` formats, bundled
  TinyStories demo, Android cross-build, emulator and physical OnePlus N10
  evidence, and limits.
- [Architecture](ARCHITECTURE.md) — the state, the read and write rules, the
  chunked kernel, the recurrent-depth variant, and the parameter accounting.
- [Findings](../FINDINGS.md) — full results, caveats, and negative results.
- [Colab walkthrough](../colab_test.ipynb) — run the verification, the real-text
  chart, and the 1M-token experiment in a notebook.
- [Contributing](../CONTRIBUTING.md) — how to run the checks and open a PR.
- [Security](../SECURITY.md) — how to report a vulnerability.

The deployed site is the single file [`index.html`](../index.html); it is served
at [palimpsest.nishantpaudel.me](https://palimpsest.nishantpaudel.me).
