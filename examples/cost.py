"""Print the inference cost of a Palimpsest config: fixed state vs a KV cache.

    python examples/cost.py
    python examples/cost.py --preset longdoc --tokens 8192,65536,1048576
    python examples/cost.py --preset base --tokens 1024,8192,1048576 --flops

The KV column is arithmetic for the same width and depth at fp16 with no GQA:

    2 * n_layer * tokens * d_model * 2 bytes

That is deliberately generous to dense attention (fp16 KV vs the fp32
fast-weight state). The state is measured from the model itself. No GPU needed.

`--flops` adds the per-token attention MAC ratio. It is asymptotic arithmetic,
not a wall-clock benchmark: at short context the dense kernel is a single
batched matmul and is faster in practice. The win here is memory and
asymptotic compute, and the docs say so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM
from palimpsest_ai.train import PRESETS


def bytes_text(n: float) -> str:
    if n >= 2**30:
        return f"{n / 2**30:,.2f} GiB"
    if n >= 2**20:
        return f"{n / 2**20:,.1f} MiB"
    if n >= 2**10:
        return f"{n / 2**10:,.1f} KiB"
    return f"{n:,.0f} B"


def kv_cache_bytes(cfg: PalimpsestConfig, tokens: int, elem_bytes: int = 2) -> int:
    """K and V for every layer at fp16/bf16, no grouped-query attention."""
    return 2 * cfg.n_layer * tokens * cfg.d_model * elem_bytes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(PRESETS), default="base")
    p.add_argument("--tokens", default="1024,8192,65536,1048576")
    p.add_argument("--run-name", default="")
    p.add_argument(
        "--vocab",
        type=int,
        default=None,
        help="vocab size for the parameter count (default: 256; longdoc uses 160)",
    )
    p.add_argument("--flops", action="store_true", help="show per-token attention MAC ratio")
    args = p.parse_args()

    d_model, n_layer, n_head, d_ff = PRESETS[args.preset]
    vocab = args.vocab if args.vocab is not None else (160 if args.preset == "longdoc" else 256)
    cfg = PalimpsestConfig(
        d_model=d_model, n_layer=n_layer, n_head=n_head, d_ff=d_ff, vocab_size=vocab
    )
    model = PalimpsestForCausalLM(cfg)
    state = model.state_bytes()
    head_dim = cfg.head_dim
    name = args.run_name or args.preset

    print(
        f"config: {name}  ({cfg.d_model}d, {cfg.n_layer} layers, {cfg.n_head} heads, "
        f"head_dim {head_dim})"
    )
    print(f"params: {model.num_parameters():,}")
    print(f"fast-weight state: {bytes_text(state)} ({state:,} bytes), constant")
    print()
    print(f"{'tokens':>10}  {'state':>10}  {'fp16 KV cache':>14}  {'ratio':>10}")
    for text in args.tokens.split(","):
        tokens = int(text.strip())
        kv = kv_cache_bytes(cfg, tokens)
        print(f"{tokens:>10,}  {bytes_text(state):>10}  {bytes_text(kv):>14}  {kv / state:>9,.0f}x")

    if args.flops:
        print()
        print("Per-token attention MACs per layer, projections excluded:")
        print("  dense:      2 * T * d_model      (grows with context)")
        print("  Palimpsest: 2 * d_model * head_dim (constant)")
        for text in args.tokens.split(","):
            tokens = int(text.strip())
            ratio = tokens / head_dim
            print(f"  at {tokens:>9,} tokens: {ratio:>10,.0f}x fewer than dense")

    print()
    print("The state is the whole inference cache: (S, prev) per layer, fp32.")
    print("The dense KV column is arithmetic, not a measured dense run.")


if __name__ == "__main__":
    main()
