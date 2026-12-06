"""Evaluate a saved long-document checkpoint without retraining.

`longdoc_qa.py --save PREFIX` writes `PREFIX_<arm>_s<seed>.pt`. This script
loads one and runs the same exact-match evaluation at any lengths, which is
useful for (a) producing a clean table from one checkpoint and (b) inspecting
the T4 run's saved models after the fact.

Usage:
  python eval_longdoc.py runs/smoke_pal_palimpsest10_s0.pt \
      --lens 256,512,1024,8192,32768,131072
"""

import argparse
from types import SimpleNamespace

import torch

from longdoc_qa import eval_length, install_hard_write_mask, vocab_size
from t4_experiment import LM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--lens", default="1024,8192,32768,131072")
    ap.add_argument("--eval-batch", type=int, default=0)
    ap.add_argument("--eval-batches", type=int, default=0)
    ap.add_argument("--stream-chunk", type=int, default=0)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--hard-write-mask", action="store_true",
                    help="diagnostic: force the write gate to zero at every "
                         "non-value token at inference")
    ap.add_argument("--no-forget", action="store_true",
                    help="pin the retention gate to 1 on load, matching the "
                         "stage-2 recipe")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg, saved = ck["cfg"], ck["args"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = LM(
        vocab_size(cfg["K"], cfg["FV"]), cfg["d"], cfg["h"], cfg["layers"],
        cfg["dff"], cfg["kind"], max_T=saved.get("max_len", 1_200_000),
        chunk=saved.get("chunk", 64), use_pos=False,
        rope=(cfg["kind"] == "softmax"),
    ).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing:
        print(f"initialised missing keys: {missing}")
    if unexpected:
        print(f"ignored unexpected keys: {unexpected}")
    model.eval()
    if (ck.get("calibration") or {}).get("kind") == "selector":
        model.hard_selector = True
        print("calibration: learned token-role selector deployed as a hard "
              "0/1 write mask")
    if args.no_forget and cfg["kind"] == "linear":
        with torch.no_grad():
            for b in model.blocks:
                b.attn.wg.weight.zero_()
                b.attn.wg.bias.fill_(20.0)
    if args.hard_write_mask and cfg["kind"] == "linear":
        install_hard_write_mask(model, cfg["K"])

    ev = SimpleNamespace(
        N=saved["N"],
        max_len=saved.get("max_len", 1_200_000),
        dense_max_len=saved.get("dense_max_len", 16_384),
        eval_batch=args.eval_batch or saved.get("eval_batch", 4),
        eval_batches=args.eval_batches or saved.get("eval_batches", 8),
        fp16=args.fp16,
        stream_chunk=args.stream_chunk or saved.get("stream_chunk", 4096),
    )
    lens = [int(v) for v in args.lens.split(",") if v]
    gen = torch.Generator(device=device).manual_seed(1234)
    n = sum(p.numel() for p in model.parameters())
    print(f"{args.checkpoint}")
    print(f"arm={cfg['kind']} params={n:,} N={ev.N} "
          f"eval={ev.eval_batch}x{ev.eval_batches}")

    rows = []
    for L in lens:
        m = eval_length(model, ev, cfg, L, device, gen, cfg["kind"])
        rows.append({"L": L, **m})
        if m["status"] == "ok":
            print(f"  L={L:8d}  acc {m['acc']:.3f}  "
                  f"peak {m['peak_mb']:.0f}MB  {m['tok_s']:,.0f} tok/s")
        else:
            print(f"  L={L:8d}  {m['status']}")

    if args.out:
        import json
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": args.checkpoint, "cfg": cfg,
                       "params": n, "evals": rows}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
