"""Render the Palimpsest chart pack.

    python make_charts.py                 # all charts into charts/
    python make_charts.py --only longdoc  # one chart

Every number is taken from the committed tables in FINDINGS.md / README.md.
This is a dev tool: it needs matplotlib, which is not in requirements.txt.
Outputs PNG (16:9, 180 dpi) and SVG for each chart.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

# ---------------------------------------------------------------------------
# Palette: ink, bone, vermilion, chartreuse. Matches the site's editorial tone.
# ---------------------------------------------------------------------------
INK = "#100e0b"
PANEL = "#17140f"
BONE = "#efe7d6"
MUTED = "#a79d8b"
GRID = "#2b261e"
LIME = "#d9f36a"
RED = "#ff5738"
AMBER = "#ffb347"

DISPLAY = "Georgia"
MONO = "Consolas"
BODY = "Segoe UI"

plt.rcParams.update(
    {
        "font.family": BODY,
        "font.size": 11,
        "text.color": BONE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "figure.facecolor": INK,
        "savefig.facecolor": INK,
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "legend.frameon": False,
    }
)

# ---------------------------------------------------------------------------
# Exact data
# ---------------------------------------------------------------------------

# Long-document associative recall (FINDINGS.md, T4 fair run).
LD_T = np.array([256, 512, 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576])
LD_PAL = np.ones(8)
LD_D10_T, LD_D10 = LD_T[:5], np.array([1.00, 1.00, 0.88, 0.00, 0.00])
LD_D50_T, LD_D50 = LD_T[:5], np.array([1.00, 1.00, 0.91, 0.06, 0.03])

# Peak eval memory in MB (FINDINGS.md).
MEM_T = np.array([256, 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576])
MEM_PAL = np.array([241, 252, 297, 358, 358, 358, 358])
MEM_D10 = np.array([231, 309, 617, 1_851])
MEM_D50 = np.array([980, 1_111, 1_640, 3_756])

# Real text, byte-level TinyStories, per seed (make_chart.py arrays).
RT_T = np.array([256, 1_024, 2_048, 4_096, 8_192])
RT_PAL = np.array(
    [
        [0.794, 0.785, 0.801, 0.777, 0.774],
        [0.799, 0.790, 0.803, 0.783, 0.778],
        [0.792, 0.783, 0.801, 0.777, 0.774],
    ]
)
RT_ROPE = np.array(
    [
        [0.861, 0.828, 0.929, 1.255, 1.996],
        [0.857, 0.832, 0.983, 1.433, 2.164],
        [0.870, 0.841, 0.896, 1.130, 1.695],
    ]
)

# Learned write selector (FINDINGS.md, learned_selector.py, 3 seeds).
SEL_N = np.array([8, 16, 32, 48])
SEL_ALL = np.array([1.00, 0.99, 0.89, 0.73])
SEL_ALL_SD = np.array([0.00, 0.00, 0.00, 0.02])
SEL_CONTENT = np.array([1.00, 0.99, 0.91, 0.77])
SEL_CONTENT_SD = np.array([0.00, 0.00, 0.01, 0.02])
SEL_TOKEN = np.array([1.00, 0.99, 0.95, 0.84])
SEL_TOKEN_SD = np.array([0.00, 0.00, 0.00, 0.01])
SEL_ORACLE = np.array([1.00, 1.00, 0.94, 0.82])
SEL_ORACLE_SD = np.array([0.00, 0.00, 0.01, 0.01])

# Capacity: 8 pairs at train, tested to 64 (FINDINGS.md / control_dense.py).
CAP_N = np.array([8, 16, 32, 64])
CAP_PAL = np.array([1.00, 0.97, 0.84, 0.45])
CAP_DENSE = np.array([0.14, 0.08, 0.09, 0.09])

# Overwrite and distinct-key capacity on a d=64 state.
OVERWRITE = {"Hebbian": 0.20, "Delta": 1.00}
CAPACITY = {"Hebbian": 0.91, "Delta": 0.32}

# Long-document configuration, for the state-vs-KV arithmetic.
LAYERS, HEADS, HEAD_DIM = 4, 7, 64
D_MODEL = 448
STATE_BYTES = 4 * LAYERS * HEADS * (HEAD_DIM**2 + HEAD_DIM)
KV_BYTES_PER_TOKEN = 2 * LAYERS * D_MODEL * 2  # K and V, fp16


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def glow(ax, x, y, color, lw=3.0, z=4):
    """A line with a soft halo, drawn as a few widening strokes."""
    for mult, alpha in ((7.0, 0.045), (4.0, 0.08), (2.2, 0.14)):
        ax.plot(
            x,
            y,
            color=color,
            lw=lw * mult,
            alpha=alpha,
            solid_capstyle="round",
            zorder=z - 1,
        )
    ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", zorder=z)


def dot(ax, x, y, color, size=64, z=6):
    ax.scatter(
        x,
        y,
        s=size,
        color=color,
        edgecolor=INK,
        linewidth=1.8,
        zorder=z,
        clip_on=False,
    )


def axes_style(ax, grid="y", xgrid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(length=0, pad=10, labelsize=11.5)
    if grid == "y":
        ax.grid(axis="y", color=GRID, lw=0.9, alpha=0.9)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.7, alpha=0.45)
    ax.set_axisbelow(True)


def title_block(fig, kicker, title, subtitle):
    fig.text(
        0.072,
        0.962,
        kicker,
        color=LIME,
        fontsize=10.5,
        fontfamily=MONO,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.072,
        0.918,
        title,
        color=BONE,
        fontsize=33,
        fontfamily=DISPLAY,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.072,
        0.858,
        subtitle,
        color=MUTED,
        fontsize=12.2,
        va="top",
    )


def footer(fig, note):
    fig.text(0.072, 0.038, note, color=MUTED, fontsize=9.2, va="bottom")
    fig.text(
        0.928,
        0.038,
        "Nishant Paudel  ·  palimpsest.nishantpaudel.me",
        color=MUTED,
        fontsize=9.2,
        ha="right",
        va="bottom",
    )


def panel_title(ax, title, sub):
    ax.text(
        0.0,
        1.085,
        title,
        transform=ax.transAxes,
        color=BONE,
        fontsize=15.5,
        fontfamily=DISPLAY,
        fontweight="bold",
        va="bottom",
    )
    ax.text(
        0.0,
        1.018,
        sub,
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9.8,
        va="bottom",
    )


def stat_card(ax, x, y, big, line1, line2, color=LIME, w=0.20, h=0.25):
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        transform=ax.transAxes,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        fc=PANEL,
        ec=color,
        lw=1.2,
        zorder=8,
        alpha=0.97,
    )
    ax.add_patch(card)
    cx = x + w / 2
    ax.text(
        cx,
        y + h * 0.64,
        big,
        transform=ax.transAxes,
        color=color,
        fontsize=35,
        fontfamily=DISPLAY,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=9,
    )
    ax.text(
        cx,
        y + h * 0.30,
        line1,
        transform=ax.transAxes,
        color=BONE,
        fontsize=9.6,
        ha="center",
        va="center",
        zorder=9,
    )
    ax.text(
        cx,
        y + h * 0.14,
        line2,
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9.0,
        ha="center",
        va="center",
        zorder=9,
    )


def save(fig, outdir, name):
    png = os.path.join(outdir, f"{name}.png")
    svg = os.path.join(outdir, f"{name}.svg")
    fig.savefig(png, dpi=180, facecolor=INK)
    fig.savefig(svg, facecolor=INK)
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {svg}")


# ---------------------------------------------------------------------------
# 1. Long-document recall
# ---------------------------------------------------------------------------


def chart_longdoc(outdir):
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.072, 0.125, 0.878, 0.625])
    ax.set_facecolor(INK)

    ax.set_xscale("log", base=2)
    ax.set_xlim(230, 1.65e6)
    ax.set_ylim(-0.03, 1.075)
    ax.set_xticks(LD_T)
    ax.set_xticklabels(["256", "512", "1K", "4K", "16K", "64K", "256K", "1M"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    axes_style(ax, grid="y", xgrid=True)
    ax.set_ylabel("exact-match accuracy", labelpad=12, fontsize=10.5)

    ax.axvline(256, color=MUTED, lw=1.0, ls=(0, (2.5, 4)), alpha=0.55, zorder=0)
    ax.text(
        256 * 1.12,
        1.052,
        "trained here · 256 tokens",
        color=MUTED,
        fontsize=9.8,
        va="top",
        ha="left",
    )

    # Dense arms: they learn at the training length, then collapse.
    glow(ax, LD_D10_T, LD_D10, RED, lw=2.2, z=3)
    glow(ax, LD_D50_T, LD_D50, AMBER, lw=2.2, z=3)
    dot(ax, LD_D10_T, LD_D10, RED, size=44, z=5)
    dot(ax, LD_D50_T, LD_D50, AMBER, size=44, z=5)

    # Palimpsest: the flat line is the story.
    glow(ax, LD_T, LD_PAL, LIME, lw=4.2, z=6)
    dot(ax, LD_T, LD_PAL, LIME, size=58, z=7)

    ax.text(
        48_000,
        1.028,
        "PALIMPSEST · 9.8M",
        color=LIME,
        fontsize=11,
        fontfamily=MONO,
        fontweight="bold",
        ha="center",
        va="bottom",
    )

    ax.annotate(
        "after 1K, dense forgets",
        xy=(4_096, 0.03),
        xytext=(1_350, 0.40),
        color=RED,
        fontsize=12.5,
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="-|>",
            color=RED,
            lw=1.4,
            alpha=0.85,
            shrinkA=4,
            shrinkB=4,
        ),
    )

    ax.annotate(
        "dense 10M",
        xy=(16_384, 0.0),
        xytext=(24_000, 0.115),
        color=RED,
        fontsize=9.5,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=RED, lw=0.9, alpha=0.65),
    )
    ax.annotate(
        "dense 50M",
        xy=(16_384, 0.03),
        xytext=(24_000, 0.225),
        color=AMBER,
        fontsize=9.5,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.9, alpha=0.65),
    )

    stat_card(
        ax,
        0.795,
        0.36,
        "1.00",
        "exact match at 1M",
        "3 seeds · 448 KB state",
    )

    title_block(
        fig,
        "LONG-CONTEXT RECALL  ·  3 SEEDS",
        "One million tokens. One flat line.",
        "Synthetic long-document recall. Palimpsest answers 32 facts from a fixed 448 KB state; "
        "same-size and 5× larger dense models lose the task after 1K tokens.",
    )
    footer(
        fig,
        "Exact-match accuracy. Palimpsest: 3 seeds, 1.00 ± 0.00. Dense rows: 1 seed, capped at 16K by the harness "
        "(not an OOM result).",
    )
    save(fig, outdir, "longdoc")


# ---------------------------------------------------------------------------
# 2. Memory: state size and measured GPU peak
# ---------------------------------------------------------------------------


def chart_memory(outdir):
    fig = plt.figure(figsize=(16, 9))
    ax_l = fig.add_axes([0.062, 0.125, 0.395, 0.585])
    ax_r = fig.add_axes([0.555, 0.125, 0.385, 0.585])
    for ax in (ax_l, ax_r):
        ax.set_facecolor(INK)
        ax.set_xscale("log", base=2)
        ax.set_xlim(230, 2.3e6)
        ax.set_xticks([256, 1_024, 16_384, 1_048_576])
        ax.set_xticklabels(["256", "1K", "16K", "1M"])
        ax.xaxis.set_minor_locator(NullLocator())
        axes_style(ax, grid="y", xgrid=True)

    # -- left: state vs KV cache -------------------------------------------
    T = np.geomspace(256, 1_048_576, 200)
    state_mib = STATE_BYTES / 2**20
    kv_mib = KV_BYTES_PER_TOKEN * T / 2**20

    ax_l.set_yscale("log")
    ax_l.set_ylim(0.22, 20_000)
    yticks = [0.4, 1, 16, 256, 4_096, 16_384]
    ylabels = ["0.4 MiB", "1 MiB", "16 MiB", "256 MiB", "4 GiB", "16 GiB"]
    ax_l.set_yticks(yticks)
    ax_l.set_yticklabels(ylabels)

    ax_l.fill_between(
        T, state_mib, kv_mib, where=kv_mib > state_mib, color=LIME, alpha=0.055, lw=0
    )
    glow(ax_l, T, kv_mib, RED, lw=2.8, z=3)
    ax_l.plot(
        [256, 1_048_576],
        [state_mib, state_mib],
        color=LIME,
        lw=4.0,
        solid_capstyle="round",
        zorder=5,
    )
    dot(ax_l, [1_048_576], [state_mib], LIME, size=54, z=6)
    dot(ax_l, [1_048_576], [KV_BYTES_PER_TOKEN * 1_048_576 / 2**20], RED, size=54, z=6)

    ax_l.text(
        256 * 1.08,
        state_mib * 1.30,
        "PALIMPSEST · 455 KiB",
        color=LIME,
        fontsize=10.2,
        fontfamily=MONO,
        fontweight="bold",
        va="bottom",
    )
    ax_l.text(
        1_048_576 * 1.12,
        state_mib,
        "455 KiB",
        color=LIME,
        fontsize=10.5,
        fontfamily=MONO,
        fontweight="bold",
        va="center",
    )
    ax_l.text(
        1_048_576 * 1.12,
        7_168,
        "7.0 GiB",
        color=RED,
        fontsize=10.5,
        fontfamily=MONO,
        fontweight="bold",
        va="center",
    )

    ax_l.text(
        0.035,
        0.77,
        "16,132×",
        transform=ax_l.transAxes,
        color=LIME,
        fontsize=31,
        fontfamily=DISPLAY,
        fontweight="bold",
        va="center",
    )
    ax_l.text(
        0.035,
        0.69,
        "less state at 1M",
        transform=ax_l.transAxes,
        color=BONE,
        fontsize=10.5,
        va="center",
    )
    ax_l.text(
        0.035,
        0.62,
        "fp16 KV, no GQA",
        transform=ax_l.transAxes,
        color=MUTED,
        fontsize=9.3,
        va="center",
    )
    panel_title(ax_l, "State size", "what the model carries, per stream")
    ax_l.set_xlabel("context length (tokens)", labelpad=12, fontsize=10.5)

    # -- right: measured peak memory --------------------------------------
    ax_r.set_ylim(0, 4_250)
    ax_r.set_yticks([0, 1_000, 2_000, 3_000, 4_000])
    ax_r.set_yticklabels(["0", "1 GB", "2 GB", "3 GB", "4 GB"])

    glow(ax_r, MEM_T[:4], MEM_D10, RED, lw=2.0, z=3)
    glow(ax_r, MEM_T[:4], MEM_D50, AMBER, lw=2.0, z=3)
    dot(ax_r, MEM_T[:4], MEM_D10, RED, size=40, z=5)
    dot(ax_r, MEM_T[:4], MEM_D50, AMBER, size=40, z=5)
    glow(ax_r, MEM_T, MEM_PAL, LIME, lw=3.4, z=6)
    dot(ax_r, MEM_T, MEM_PAL, LIME, size=44, z=7)

    ax_r.text(
        1_048_576 * 0.92,
        520,
        "358 MB flat",
        color=LIME,
        fontsize=10.5,
        fontfamily=MONO,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_r.annotate(
        "3.76 GB",
        xy=(16_384, 3_756),
        xytext=(3_000, 3_980),
        color=AMBER,
        fontsize=9.6,
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.9, alpha=0.7),
    )
    ax_r.annotate(
        "1.85 GB",
        xy=(16_384, 1_851),
        xytext=(2_100, 2_350),
        color=RED,
        fontsize=9.6,
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=RED, lw=0.9, alpha=0.7),
    )
    ax_r.axvline(
        16_384, color=MUTED, lw=1.0, ls=(0, (2.5, 4)), alpha=0.5, zorder=0
    )
    ax_r.text(
        16_384 * 0.92,
        4_110,
        "harness cap",
        color=MUTED,
        fontsize=8.8,
        ha="right",
        va="top",
    )
    panel_title(ax_r, "Measured GPU peak", "evaluation, Tesla T4, fp16")
    ax_r.set_xlabel("evaluation length (tokens)", labelpad=12, fontsize=10.5)

    title_block(
        fig,
        "MEMORY  ·  CONSTANT VS O(N)",
        "The state does not grow.",
        "455 KiB at 1M tokens against 7.0 GiB of fp16 KV. Measured peak stays flat at 358 MB.",
    )
    footer(
        fig,
        "State = S plus key carry (fp32). KV is arithmetic for fp16 without GQA at the same width and depth, not a "
        "measured dense run. Dense peaks stop at the 16K harness cap.",
    )
    save(fig, outdir, "memory")


# ---------------------------------------------------------------------------
# 3. Real text
# ---------------------------------------------------------------------------


def chart_realtext(outdir):
    pm, ps = RT_PAL.mean(0), RT_PAL.std(0, ddof=1)
    rm, rs = RT_ROPE.mean(0), RT_ROPE.std(0, ddof=1)

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.075, 0.125, 0.875, 0.625])
    ax.set_facecolor(INK)

    ax.set_xscale("log", base=2)
    ax.set_xlim(230, 18_000)
    ax.set_ylim(0.68, 2.32)
    ax.set_xticks(RT_T)
    ax.set_xticklabels(["256", "1K", "2K", "4K", "8K"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2])
    axes_style(ax, grid="y", xgrid=True)

    ax.axvline(1_024, color=MUTED, lw=1.0, ls=(0, (2.5, 4)), alpha=0.55, zorder=0)
    ax.text(
        1_024 * 1.08,
        2.29,
        "trained here · 1K",
        color=MUTED,
        fontsize=9.8,
        va="top",
        ha="left",
    )

    ax.fill_between(RT_T, rm - rs, rm + rs, color=RED, alpha=0.14, lw=0, zorder=1)
    ax.fill_between(RT_T, pm - ps, pm + ps, color=LIME, alpha=0.18, lw=0, zorder=1)

    glow(ax, RT_T, rm, RED, lw=2.9, z=4)
    glow(ax, RT_T, pm, LIME, lw=3.2, z=5)
    dot(ax, RT_T, rm, RED, size=46, z=6)
    dot(ax, RT_T, pm, LIME, size=46, z=7)

    ax.text(
        8_192 * 1.10,
        pm[-1] + 0.045,
        "0.775",
        color=LIME,
        fontsize=27,
        fontfamily=DISPLAY,
        fontweight="bold",
        va="center",
    )
    ax.text(
        8_192 * 1.10,
        pm[-1] - 0.042,
        "flat to 8K",
        color=MUTED,
        fontsize=9.8,
        va="center",
    )
    ax.text(
        8_192 * 1.10,
        rm[-1],
        "1.952",
        color=RED,
        fontsize=27,
        fontfamily=DISPLAY,
        fontweight="bold",
        va="center",
    )
    ax.text(
        8_192 * 1.10,
        rm[-1] - 0.105,
        "+134%",
        color=RED,
        fontsize=10.5,
        fontfamily=MONO,
        fontweight="bold",
        va="center",
    )

    ax.annotate(
        "dense + RoPE",
        xy=(4_096, 1.273),
        xytext=(2_600, 1.56),
        color=RED,
        fontsize=11.5,
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color=RED, lw=1.0, alpha=0.65),
    )

    ax.set_xlabel("evaluation length (tokens)", labelpad=12, fontsize=10.5)
    ax.set_ylabel("validation loss (nats) · lower is better", labelpad=12, fontsize=10.5)

    title_block(
        fig,
        "BYTE-LEVEL TINYSTORIES  ·  3 SEEDS",
        "Real text. No collapse.",
        "Validation loss at 8× the training context. The position-free 7.3M arm stays flat; the matched RoPE "
        "transformer rises 134% from its own 1K value.",
    )
    footer(
        fig,
        "Matched parameters (7,309,878 vs 7,289,088). 2,000 steps, 3 seeds, training context 1,024. Shaded bands = "
        "±1 std. A degradation-robustness result, not a scale claim.",
    )
    save(fig, outdir, "realtext")


# ---------------------------------------------------------------------------
# 4. Capacity and overwrite
# ---------------------------------------------------------------------------


def chart_capacity(outdir):
    fig = plt.figure(figsize=(16, 9))
    ax_l = fig.add_axes([0.072, 0.125, 0.395, 0.585])
    ax_r = fig.add_axes([0.560, 0.125, 0.370, 0.585])
    for ax in (ax_l, ax_r):
        ax.set_facecolor(INK)
        axes_style(ax, grid="y", xgrid=True)

    # -- left: recall vs stream length ------------------------------------
    ax_l.set_xscale("log", base=2)
    ax_l.set_xlim(7.2, 115)
    ax_l.set_ylim(0, 1.08)
    ax_l.set_xticks(CAP_N)
    ax_l.set_xticklabels(["8", "16", "32", "64"])
    ax_l.xaxis.set_minor_locator(NullLocator())
    ax_l.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_l.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax_l.set_ylabel("exact-match accuracy", labelpad=12, fontsize=10.2)

    glow(ax_l, CAP_N, CAP_DENSE, RED, lw=2.2, z=3)
    dot(ax_l, CAP_N, CAP_DENSE, RED, size=42, z=5)
    glow(ax_l, CAP_N, CAP_PAL, LIME, lw=3.2, z=6)
    dot(ax_l, CAP_N, CAP_PAL, LIME, size=48, z=7)

    ax_l.scatter(
        [64],
        [0.54],
        s=92,
        facecolor=INK,
        edgecolor=LIME,
        linewidth=2.0,
        zorder=8,
        clip_on=False,
    )
    ax_l.text(
        67,
        0.54,
        "0.54 · 1,500 steps",
        color=LIME,
        fontsize=9.2,
        ha="left",
        va="center",
    )
    ax_l.text(
        8.4,
        0.92,
        "29K Palimpsest",
        color=LIME,
        fontsize=10.2,
        fontfamily=MONO,
        fontweight="bold",
        va="center",
    )
    ax_l.text(
        63,
        0.17,
        "116K dense",
        color=RED,
        fontsize=10.2,
        fontfamily=MONO,
        fontweight="bold",
        ha="right",
        va="center",
    )
    ax_l.annotate(
        "4× the parameters,\nstill at the marginal",
        xy=(24, 0.085),
        xytext=(9.2, 0.48),
        color=RED,
        fontsize=9.3,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=RED, lw=0.9, alpha=0.6),
    )
    panel_title(ax_l, "Recall capacity", "trained on 8 pairs, tested to 64")
    ax_l.set_xlabel("distinct key–value pairs in the stream", labelpad=12, fontsize=10.2)

    # -- right: overwrite vs capacity -------------------------------------
    ax_r.set_xlim(0, 1.10)
    ax_r.set_ylim(0, 1.85)
    ax_r.set_yticks([0.52, 1.42])
    ax_r.set_yticklabels(
        ["capacity\nat 256 keys", "overwrite\nafter 8 rewrites"], fontsize=10.2
    )
    ax_r.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_r.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax_r.tick_params(axis="y", pad=14)

    for y in (0.52, 1.42):
        ax_r.plot([0, 1.0], [y, y], color=GRID, lw=2.0, zorder=2, solid_capstyle="round")

    rows = [
        (1.42, "overwrite", OVERWRITE),
        (0.52, "capacity", CAPACITY),
    ]
    for y, _, vals in rows:
        hb, dl = vals["Hebbian"], vals["Delta"]
        ax_r.plot([hb, dl], [y, y], color=BONE, lw=1.4, alpha=0.25, zorder=3)
        ax_r.scatter(
            [hb], [y], s=150, color=BONE, edgecolor=INK, linewidth=1.8, zorder=6
        )
        ax_r.scatter(
            [dl], [y], s=150, color=AMBER, edgecolor=INK, linewidth=1.8, zorder=6
        )
        ax_r.text(
            hb,
            y + 0.19,
            f"{hb:.2f}",
            color=BONE,
            fontsize=12.5,
            fontfamily=MONO,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
        ax_r.text(
            dl,
            y + 0.19,
            f"{dl:.2f}",
            color=AMBER,
            fontsize=12.5,
            fontfamily=MONO,
            fontweight="bold",
            ha="center",
            va="bottom",
        )

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BONE,
               markeredgecolor=INK, markersize=9, label="Hebbian"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=AMBER,
               markeredgecolor=INK, markersize=9, label="Delta"),
    ]
    ax_r.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        fontsize=9.8,
        handletextpad=0.5,
        columnspacing=1.6,
        labelcolor=BONE,
    )
    panel_title(ax_r, "Two different jobs", "delta fixes overwrite, not capacity")
    ax_r.set_xlabel("accuracy", labelpad=12, fontsize=10.2)

    title_block(
        fig,
        "CAPACITY  ·  OVERWRITE  ·  d = 64 STATE",
        "Small state. Sharp writes.",
        "A 29K writer recalls more than a 4× larger dense model. Delta fixes overwrite; Hebbian holds more keys.",
    )
    footer(
        fig,
        "Capacity: 28,930-param writer, 16 KB state, 800 steps (the 1,500-step point is the same model trained "
        "longer). Dense control: 116,096 params. Overwrite/capacity: d = 64 state.",
    )
    save(fig, outdir, "capacity")


# ---------------------------------------------------------------------------
# 5. Learned write selector
# ---------------------------------------------------------------------------


def chart_selector(outdir):
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.072, 0.145, 0.878, 0.605])
    ax.set_facecolor(INK)

    ax.set_xscale("log", base=2)
    ax.set_xlim(6.4, 64)
    ax.set_ylim(0.62, 1.02)
    ax.set_xticks(SEL_N)
    ax.set_xticklabels([str(n) for n in SEL_N])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    axes_style(ax, grid="y", xgrid=True)
    ax.set_xlabel("facts in the document (N)", labelpad=12, fontsize=10.5)
    ax.set_ylabel("exact match", labelpad=12, fontsize=10.5)

    ax.axvline(32, color=MUTED, lw=1.0, ls=(0, (2.5, 4)), alpha=0.55, zorder=0)
    ax.text(
        32 * 1.06,
        1.008,
        "trained here · N = 32",
        color=MUTED,
        fontsize=9.8,
        va="top",
        ha="left",
    )

    def line(x, y, sd, color, lw=2.3, ls="-", z=4):
        ax.errorbar(
            x,
            y,
            yerr=sd,
            fmt="none",
            ecolor=color,
            alpha=0.5,
            capsize=4,
            lw=1.1,
            zorder=z - 1,
        )
        ax.plot(
            x,
            y,
            color=color,
            lw=lw,
            ls=ls,
            solid_capstyle="round",
            zorder=z,
        )
        dot(ax, x, y, color, size=32, z=z + 1)

    line(SEL_N, SEL_ALL, SEL_ALL_SD, AMBER, z=4)
    line(SEL_N, SEL_CONTENT, SEL_CONTENT_SD, MUTED, z=5)
    line(SEL_N, SEL_ORACLE, SEL_ORACLE_SD, BONE, lw=1.9, ls=(0, (4, 3)), z=6)
    glow(ax, SEL_N, SEL_TOKEN, LIME, lw=3.1, z=8)
    dot(ax, SEL_N, SEL_TOKEN, LIME, size=36, z=9)

    ax.annotate(
        "",
        xy=(50, SEL_TOKEN[-1]),
        xytext=(50, SEL_ALL[-1]),
        arrowprops=dict(arrowstyle="<->", color=LIME, lw=1.5, shrinkA=0, shrinkB=0),
        zorder=5,
    )
    ax.text(
        52,
        (SEL_TOKEN[-1] + SEL_ALL[-1]) / 2,
        f"+{SEL_TOKEN[-1] - SEL_ALL[-1]:.2f}\nat N=48",
        color=LIME,
        fontsize=9.8,
        va="center",
        ha="left",
        linespacing=1.35,
    )

    stat_card(
        ax,
        0.030,
        0.700,
        "0",
        "hand labels",
        "the gate found the role",
        color=LIME,
        w=0.235,
        h=0.235,
    )

    handles = [
        Line2D([0], [0], color=AMBER, lw=2.3, label="write everything"),
        Line2D([0], [0], color=MUTED, lw=2.3, label="learned · content only"),
        Line2D([0], [0], color=BONE, lw=1.9, ls=(0, (4, 3)),
               label="oracle mask (supervisor)"),
        Line2D([0], [0], color=LIME, lw=3.1, label="learned · per-token"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.015),
        ncol=2,
        fontsize=9.8,
        handlelength=2.0,
        columnspacing=1.6,
        labelcolor=BONE,
        borderpad=0.2,
    )

    title_block(
        fig,
        "SELECTOR  ·  NO LABELS, JUST THE LOSS",
        "The selector is learnable.",
        "A learned gate matches the oracle and beats write-everything by 11 points at N=48.",
    )
    footer(
        fig,
        "Controlled recall: 32 pairs, d=64, 800 steps, 3 seeds. No memory = 0.00. "
        "Scope: the mask is learnable; not yet the 1M run.",
    )
    save(fig, outdir, "selector")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

CHARTS = {
    "longdoc": chart_longdoc,
    "memory": chart_memory,
    "realtext": chart_realtext,
    "capacity": chart_capacity,
    "selector": chart_selector,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="charts")
    parser.add_argument("--only", choices=sorted(CHARTS), default=None)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    names = [args.only] if args.only else list(CHARTS)
    for name in names:
        CHARTS[name](args.outdir)


if __name__ == "__main__":
    main()
