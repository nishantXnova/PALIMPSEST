# Palimpsest figures

Five standalone charts, generated from the committed result tables in
[`FINDINGS.md`](../FINDINGS.md). Every point is a measured number; nothing is
illustrative.

| file | what it shows |
|---|---|
| `longdoc.png` / `.svg` | Exact-match recall from 256 to 1,048,576 tokens. Palimpsest stays at 1.00; the 10M and 50M dense arms collapse after 1K. |
| `memory.png` / `.svg` | Left: 455 KiB state versus an fp16 KV cache that reaches 7.0 GiB at 1M (16,132×). Right: measured T4 peak memory, flat at 358 MB. |
| `realtext.png` / `.svg` | Byte-level TinyStories validation loss at 8× the training context. Position-free stays flat; matched RoPE rises 134%. |
| `capacity.png` / `.svg` | A 29K writer versus a 4× larger dense control, plus the overwrite/capacity split between the delta rule and Hebbian writes. |
| `selector.png` / `.svg` | A learned write gate versus an oracle mask and write-everything in a controlled 32–48 fact task. No labels; the gate matches the oracle there. It does not transfer to the 10M long-document run, which still uses the supervised mask. |

The canvases are 16:9 at 180 dpi (2880 × 1620 PNG) plus a vector SVG. The
palette is ink `#100e0b`, bone `#efe7d6`, vermilion `#ff5738`, chartreuse
`#d9f36a`, and amber `#ffb347`.

Regenerate all five:

```bash
python make_charts.py
```

Or one:

```bash
python make_charts.py --only longdoc
```

`matplotlib` is a dev dependency and is not in `requirements.txt`.

## Reading notes

- The long-document dense rows are **one seed** and stop at 16K because that is
  the harness cap, not an out-of-memory event. Palimpsest is three seeds.
- The KV-cache curve is arithmetic for the same width and depth at fp16 with no
  GQA. It is deliberately generous to the dense comparator.
- The real-text bands are ±1 sample standard deviation over three seeds. It is a
  degradation-robustness result, not a scale claim.
- In the capacity chart, the 0.54 point is the same 28,930-parameter model
  trained for 1,500 steps instead of 800. Delta fixes overwrite; Hebbian holds
  more distinct keys. They are different tools, not a ranking.
