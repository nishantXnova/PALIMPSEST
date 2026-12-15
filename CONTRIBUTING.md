# Contributing

Thanks for looking. This is a research preview, so the most useful contributions
are reproductions, negative results, and clear bug reports.

## Ground rules

- **Honesty over polish.** If a number does not reproduce, say so with the
  command and the environment. Negative results are welcome and are part of the
  project.
- **Do not add claims that are not measured.** Every headline number should map
  to a script in the repo and a table in [`FINDINGS.md`](FINDINGS.md).
- Keep changes small and focused. One idea per pull request.

## Before you open a PR

Run the checks that do not need a GPU:

```bash
pip install -e . --no-deps
python tests/test_api.py      # API, streaming, dtype and parity checks
python tests/test_quality.py  # learning gate + 20K-token flat state
python gradcheck.py          # dense backward, ~1e-7
python gradcheck_palimpsest.py
python gradcheck_chain.py
python test_chunked.py       # chunked kernel == scan, ~1e-7
python delta_rule_check.py
python tests/test_native_runtime.py  # portable formats + C parity (needs cc/gcc/clang)
```

All of these should print a pass and exit 0. `test_chunked.py` also reports the
CPU speedup. The package tests need only PyTorch; the research checks also use
NumPy.

## Pull requests

- Describe **what changed and why**.
- Include the command you ran and the output for any result you touch.
- If you change a headline number, update the matching table in
  [`FINDINGS.md`](FINDINGS.md) and the site panel in `index.html`.
- Do not commit checkpoints, logs, or local scratch directories (`runs/`,
  `files/`, `promos/`, `*.log` are ignored).

## Style

- Python: standard library style, 4-space indents, `ruff` defaults (see
  `pyproject.toml`).
- Docs: plain Markdown, no unmeasured adjectives. State the experiment, the
  seeds, and the limit.

## Reporting bugs

Open an issue with the bug template. Include the command, the full traceback,
and the output of:

```bash
python -c "import sys, numpy; print(sys.version); print('numpy', numpy.__version__)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```
