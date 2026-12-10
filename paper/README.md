# Palimpsest paper

**Palimpsest: Constant-Memory Language Modeling with a Gated Fast-Weight State**

Nishant Paudel · Independent Researcher
[github.com/nishantXnova](https://github.com/nishantXnova) ·
[palimpsest.nishantpaudel.me](https://palimpsest.nishantpaudel.me)

- [`palimpsest.pdf`](palimpsest.pdf) — compiled paper (12 pages)
- [`palimpsest.tex`](palimpsest.tex) — LaTeX source

Build the PDF with a TeX distribution:

```bash
pdflatex palimpsest.tex
pdflatex palimpsest.tex
```

The paper is a research preview. It reports the synthetic 1M-token recall
result and the real-text TinyStories result as separate claims, and it lists
the supervised selector, key curriculum, `--no-forget` retention, single-seed
dense long-context arms, and scale limits explicitly. The code and reproduction
commands are in the repository root.
