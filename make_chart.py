"""Render `chart-realtext.png` from a `t4_experiment.py` result JSON.

    python make_chart.py                                  # committed arrays
    python make_chart.py --json runs/t4_nopos_3seed.json  # your own run

The fallback arrays are the exact per-seed values behind the table in
FINDINGS.md, so the chart is reproducible without a GPU. When a JSON is given,
per-seed validation losses are re-read from it and the ±1 std bands are computed
across seeds (sample std, ddof=1) — not taken from the JSON's own summary.

This is a dev tool: it needs matplotlib, which is not in requirements.txt.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

# Exact 3-seed arrays behind the README/FINDINGS table (train T=1,024, --no-pos).
T = np.array([256, 1024, 2048, 4096, 8192])
# Each row is one seed; columns are T = 256, 1024, 2048, 4096, 8192.
FALLBACK = {
    "palimpsest": np.array([
        [0.794, 0.785, 0.801, 0.777, 0.774],
        [0.799, 0.790, 0.803, 0.783, 0.778],
        [0.792, 0.783, 0.801, 0.777, 0.774],
    ]),
    "rope": np.array([
        [0.861, 0.828, 0.929, 1.255, 1.996],
        [0.857, 0.832, 0.983, 1.433, 2.164],
        [0.870, 0.841, 0.896, 1.130, 1.695],
    ]),
}

BG = "#0a0c10"
FG = "#f3f0e9"
MUTED = "#8b929c"
GRID = "#1b1f26"
GREEN = "#3ddc84"
RED = "#ff5a5f"


def load(path: str) -> dict[str, np.ndarray]:
    """Return {arm: seeds x lengths} from a t4_experiment JSON."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    runs = payload["results"]
    arms = sorted({r["arm"] for r in runs})
    out = {}
    for arm in arms:
        rows = []
        for r in runs:
            if r["arm"] != arm:
                continue
            rows.append([r["val"][str(t)] for t in T])
        out[arm] = np.array(rows, dtype=float)
    return out


def render(series: dict[str, np.ndarray], out_path: str) -> None:
    pal, rope = series["palimpsest"], series["rope"]
    pm, ps = pal.mean(0), pal.std(0, ddof=1)
    rm, rs = rope.mean(0), rope.std(0, ddof=1)

    names = {f.name for f in fm.fontManager.ttflist}
    sans = next((n for n in ["Inter", "Segoe UI", "Arial", "DejaVu Sans"] if n in names),
                "DejaVu Sans")
    mono = next((n for n in ["JetBrains Mono", "Consolas", "DejaVu Sans Mono"] if n in names),
                "monospace")
    plt.rcParams.update({"font.family": sans, "axes.unicode_minus": False})

    fig = plt.figure(figsize=(13.33, 7.5), dpi=150)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.075, 0.115, 0.90, 0.65])
    ax.set_facecolor(BG)

    ax.axvspan(230, 1024, color="#ffffff", alpha=0.022, lw=0, zorder=0)
    ax.axvline(1024, color=MUTED, lw=1.1, ls=(0, (3, 4)), alpha=0.75, zorder=0)
    ax.text(1024, 2.275, "  training length", color=MUTED, fontsize=11.5,
            va="top", ha="left")

    ax.fill_between(T, pm - ps, pm + ps, color=GREEN, alpha=0.22, lw=0, zorder=1)
    ax.fill_between(T, rm - rs, rm + rs, color=RED, alpha=0.15, lw=0, zorder=1)

    for lw, a in [(12, 0.035), (7, 0.07), (4, 0.13)]:
        ax.plot(T, rm, color=RED, lw=lw, alpha=a, solid_capstyle="round", zorder=2)
        ax.plot(T, pm, color=GREEN, lw=lw, alpha=a, solid_capstyle="round", zorder=2)
    ax.plot(T, rm, color=RED, lw=2.8, zorder=4, solid_capstyle="round")
    ax.plot(T, pm, color=GREEN, lw=2.8, zorder=4, solid_capstyle="round")
    ax.scatter(T, rm, s=44, color=RED, zorder=5, edgecolor=BG, linewidth=1.6)
    ax.scatter(T, pm, s=44, color=GREEN, zorder=5, edgecolor=BG, linewidth=1.6)

    ax.set_xscale("log", base=2)
    ax.set_xlim(230, 9200)
    ax.set_ylim(0.70, 2.30)
    ax.xaxis.set_major_locator(FixedLocator(T))
    ax.xaxis.set_major_formatter(FixedFormatter(["256", "1K", "2K", "4K", "8K"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2])
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.grid(axis="x", color=GRID, lw=0.7, alpha=0.55)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=13, length=0, pad=10)
    ax.set_xlabel("context length at evaluation (tokens)", color=MUTED,
                  fontsize=13, labelpad=14)
    ax.set_ylabel("validation loss (nats)", color=MUTED, fontsize=13, labelpad=14)

    handles = [
        Line2D([0], [0], color=GREEN, lw=3,
               label=f"Palimpsest (position-free)   {pm[-1]:.3f} ± {ps[-1]:.3f}"),
        Line2D([0], [0], color=RED, lw=3,
               label=f"dense + RoPE                 {rm[-1]:.3f} ± {rs[-1]:.3f}"),
    ]
    leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=12.5,
                    handlelength=2.4, borderpad=0.2, labelcolor=FG,
                    prop={"family": mono, "size": 12.5})
    leg.set_zorder(10)

    ax.annotate("+134%", xy=(5000, 1.47), xytext=(5500, 1.78),
                color=RED, fontsize=20, fontweight="bold", ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=RED, lw=1.2, alpha=0.6,
                                shrinkA=4, shrinkB=6))
    ax.annotate("flat", xy=(4096, pm[3]), xytext=(5000, 0.86),
                color=GREEN, fontsize=20, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=1.2, alpha=0.65,
                                shrinkA=2, shrinkB=8))

    fig.text(0.075, 0.955, "PALIMPSEST", color=GREEN, fontsize=12.5,
             fontfamily=mono, fontweight="bold", va="top")
    fig.text(0.075, 0.905, "Flat to 8× its training length.", color=FG,
             fontsize=31, fontweight="bold", va="top")
    fig.text(0.075, 0.845,
             "Validation loss on byte-level TinyStories · 2,000 steps · 3 seeds · "
             "matched params (7.31M vs 7.29M)",
             color=MUTED, fontsize=13, va="top")
    fig.text(0.075, 0.805,
             "Position-free linear arm vs dense + RoPE. Shaded band = ±1 std over 3 seeds.",
             color=MUTED, fontsize=12.5, va="top")
    fig.text(0.975, 0.035, "Nishant Paudel · palimpsest.nishantpaudel.me",
             color=MUTED, fontsize=10.5, ha="right", va="bottom")

    fig.savefig(out_path, facecolor=BG, dpi=150, bbox_inches=None)
    print(f"wrote {out_path}")
    print("palimpsest", np.round(pm, 4), "±", np.round(ps, 4))
    print("rope      ", np.round(rm, 4), "±", np.round(rs, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="", help="t4_experiment.py --out file")
    ap.add_argument("--out", default="chart-realtext.png")
    args = ap.parse_args()

    if args.json:
        series = load(args.json)
        missing = {"palimpsest", "rope"} - series.keys()
        if missing:
            raise SystemExit(f"{args.json} is missing arms: {sorted(missing)}")
    else:
        series = FALLBACK
    render(series, args.out)


if __name__ == "__main__":
    main()
