"""Stage 2: fit the learned token-role selector for the write gate.

Stage 1 trains the read circuit but never has to learn *when* to write: at a
short training filler the noise is tolerable and the cross-entropy is already
zero.  The raw write gate therefore stays open on filler, and long documents
drown the facts in junk.

The selector (`wn`) is a per-layer linear head that multiplies the write gate.
It is initialised to ~1 everywhere, so stage 1 is unchanged.  Here the whole
checkpoint is frozen and only the selector is trained (binary cross-entropy,
value token vs not).  With the selector at ~0 on non-value tokens the state is
a clean sum of the key/value facts, which is exactly the fixed-size memory the
experiment is about.

Usage:
  python calibrate_gates.py runs/probe_palimpsest10_s0.pt \
      --out runs/probe_sel.pt --filler 512 --steps 400

Then evaluate normally:
  python eval_longdoc.py runs/probe_sel.pt --lens 1024,8192,32768,131072
"""

import argparse

import torch
import torch.nn.functional as F

from longdoc_qa import make_train_batch, vocab_size
from t4_experiment import LM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--filler", type=int, default=512,
                    help="max filler length used for calibration")
    ap.add_argument("--no-forget", action="store_true",
                    help="also make the retention gate exactly 1 everywhere")
    ap.add_argument("--log-every", type=int, default=50)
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

    if cfg["kind"] != "linear":
        raise SystemExit("gate calibration is only for the linear arm")

    if args.no_forget:
        with torch.no_grad():
            for b in model.blocks:
                b.attn.wg.weight.zero_()
                b.attn.wg.bias.fill_(20.0)

    # Only the shared token-role selector trains.
    for p in model.parameters():
        p.requires_grad_(False)
    model.wn.weight.requires_grad_(True)
    model.wn.bias.requires_grad_(True)
    sel_params = [model.wn.weight, model.wn.bias]

    captures = []
    hooks = [model.wn.register_forward_hook(
        lambda _m, _i, out: captures.append(out))]

    opt = torch.optim.Adam(sel_params, lr=args.lr)
    gen = torch.Generator(device=device).manual_seed(7)
    N, M, K = saved["N"], saved["M"], cfg["K"]

    print(f"{args.checkpoint} -> {args.out or '(not saved)'}")
    print(f"params={sum(p.numel() for p in model.parameters()):,} "
          f"N={N} filler<= {args.filler} steps={args.steps}")

    for step in range(args.steps):
        # Alternate a long filler with a random length, so the selector sees
        # both the clean and the noise-heavy states it will meet at test time.
        Ffill = args.filler if step % 2 == 0 else int(
            torch.randint(0, args.filler + 1, (1,)).item())
        x, _y, _mask = make_train_batch(
            args.batch, N, Ffill, min(M, N), K, cfg["FV"], gen, device)
        captures.clear()
        model(x)
        is_value = (x >= K) & (x < 2 * K)
        pos_weight = torch.tensor(
            float((~is_value).sum()) / max(1.0, float(is_value.sum())),
            device=device)
        logit = captures[0]
        target = is_value.float().unsqueeze(-1).expand_as(logit)
        loss = F.binary_cross_entropy_with_logits(
            logit.float(), target, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            with torch.no_grad():
                sel = torch.sigmoid(logit.float())
                acc = ((sel > 0.5)
                       == is_value.unsqueeze(-1)).float().mean()
                print(f"  step {step:4d}  v {float(sel[is_value].mean()):.4f}"
                      f"  nv {float(sel[~is_value].mean()):.2e}"
                      f"  acc {float(acc):.4f}")

    for h in hooks:
        h.remove()

    # The selector only ever sees E(token), so its decision is a property of
    # the token id.  Report per-id accuracy: the deployment mask is exact iff
    # every id is classified correctly.
    with torch.no_grad():
        ids = torch.arange(model.vocab, device=device)
        logit = model.wn(model.E(ids))
        pred = (torch.sigmoid(logit) > 0.5)
        role = (ids >= K) & (ids < 2 * K)
        agree = (pred == role[:, None])
        wrong = ids[(~agree).any(1)]
        print(f"  per-id selector accuracy: {float(agree.all(1).float().mean()):.4f}"
              f"  wrong ids: {wrong.tolist()[:20]}")

    out = args.out or (args.checkpoint.replace(".pt", "") + "_sel.pt")
    torch.save({"model": model.state_dict(), "cfg": cfg, "args": saved,
                "calibration": {"steps": args.steps, "filler": args.filler,
                                "no_forget": args.no_forget,
                                "kind": "selector"}}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
