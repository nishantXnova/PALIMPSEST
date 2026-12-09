"""Convert a research checkpoint (`t4_experiment.LM`) to the public package format.

    python examples/convert_legacy.py --checkpoint runs/probe448_sel2.pt \\
        --out checkpoints/longdoc --verify

The research scripts save `{"model": state_dict, "cfg": ..., "args": ...}`.
This maps those names onto `PalimpsestForCausalLM` and writes `config.json` +
`model.pt`, loadable with `from_pretrained`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM


def infer(state_dict: dict, cfg: dict, args: dict) -> dict:
    vocab, d_model = state_dict["E.weight"].shape
    out = dict(
        vocab_size=int(vocab),
        d_model=int(d_model),
        n_layer=int(cfg.get("layers", 4)),
        n_head=int(cfg.get("h", 6)),
        d_ff=int(cfg.get("dff", 4 * d_model)),
        chunk_size=int(args.get("chunk", 64)),
        rule="hebbian",
        use_write_selector="wn.weight" in state_dict,
        write_selector_bias=10.0,
        use_position_embeddings="pos.weight" in state_dict,
        max_position_embeddings=(
            int(state_dict["pos.weight"].shape[0]) if "pos.weight" in state_dict else 8192
        ),
        retention_gate_bias=args.get("gate_bias"),
        write_gate_bias=args.get("write_bias"),
    )
    if args.get("delta"):
        out["rule"] = "legacy-delta"
    return out


def verify(state_dict: dict, package, config, dump: dict) -> None:
    try:
        import t4_experiment
    except Exception as exc:  # pragma: no cover - optional local check
        print(f"skip verify: {exc}")
        return
    legacy = t4_experiment.LM(
        config.vocab_size,
        config.d_model,
        config.n_head,
        config.n_layer,
        config.d_ff,
        "linear",
        delta=(config.rule == "legacy-delta"),
        max_T=max(256, config.max_position_embeddings),
        chunk=config.chunk_size,
        use_pos=config.use_position_embeddings,
        rope=False,
        rule=config.rule,
    )
    legacy.load_state_dict(state_dict)
    legacy.eval()
    x = torch.randint(0, config.vocab_size, (2, 63))
    with torch.no_grad():
        a = legacy(x)
        b = package(x).logits
    print(f"verify max |diff| = {(a - b).abs().max().item():.2e}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--rule", choices=["hebbian", "delta", "gated-delta"], default=None)
    args = p.parse_args()

    dump = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = dump.get("model", dump)
    cfg = dump.get("cfg", {})
    run_args = dump.get("args", {})
    kwargs = infer(state_dict, cfg, run_args)
    if args.rule:
        kwargs["rule"] = args.rule
    config = PalimpsestConfig(**kwargs)
    model = PalimpsestForCausalLM.from_legacy_state_dict(config, state_dict)
    model.eval()
    model.save_pretrained(args.out)
    print(
        f"wrote {args.out}: {model.num_parameters():,} params, "
        f"state {model.state_bytes() / 1024:.1f} KiB, rule {config.rule}"
    )
    if args.verify:
        verify(state_dict, model, config, dump)


if __name__ == "__main__":
    main()
