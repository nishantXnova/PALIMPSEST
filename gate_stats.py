"""Inspect the learned write path: value vs non-value distributions.

Prints per-layer quantiles of the raw write gate, the shared token-role
selector, and their product (the effective write the state actually sees).
After stage 2 the selector should be ~1 on value tokens and ~0 on every other
token, which is what keeps the fast-weight state clean at long range.
"""

import argparse

import torch

from longdoc_qa import make_train_batch, vocab_size
from t4_experiment import LM


def stats(w, is_value):
    m = is_value.unsqueeze(-1).expand_as(w)
    w, m = w.reshape(-1), m.reshape(-1)
    v, nv = w[m], w[~m]
    q = torch.quantile(
        nv, torch.tensor([0.5, 0.9, 0.99, 0.999], dtype=torch.float32))
    return (f"value mean {v.mean():.4f} p10 {torch.quantile(v, 0.1):.4f}  |  "
            f"non-value mean {nv.mean():.5f} p50 {q[0]:.5f} p90 {q[1]:.5f} "
            f"p99 {q[2]:.5f} p99.9 {q[3]:.5f}  "
            f"frac>0.1 {float((nv > 0.1).float().mean()):.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--filler", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg, saved = ck["cfg"], ck["args"]
    model = LM(
        vocab_size(cfg["K"], cfg["FV"]), cfg["d"], cfg["h"], cfg["layers"],
        cfg["dff"], cfg["kind"], max_T=saved.get("max_len", 1_200_000),
        chunk=saved.get("chunk", 64), use_pos=False,
        rope=(cfg["kind"] == "softmax"),
    )
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing:
        print(f"initialised missing keys: {missing}")
    if unexpected:
        print(f"ignored unexpected keys: {unexpected}")
    model.eval()

    gen = torch.Generator().manual_seed(3)
    x, _y, _m = make_train_batch(
        args.batch, saved["N"], args.filler, min(saved["M"], saved["N"]),
        cfg["K"], cfg["FV"], gen, "cpu")
    is_value = (x >= cfg["K"]) & (x < 2 * cfg["K"])

    with torch.no_grad():
        h = model.E(x)
        sel = (torch.sigmoid(model.wn(h).float())
               if model.wn is not None else None)
        if sel is not None:
            print(f"selector: {stats(sel, is_value)}")
        for i, b in enumerate(model.blocks):
            write = torch.sigmoid(b.attn.ww(b.ln1(h)).float())
            eff = write if sel is None else write * sel
            print(f"L{i} write:      {stats(write, is_value)}")
            print(f"L{i} effective:  {stats(eff, is_value)}")
            h = b(h)


if __name__ == "__main__":
    main()
