"""Long-document QA: 10M Palimpsest vs 10M dense vs 50M dense.

The task is deliberately simple and exactly checkable:

    key_1 value_1 key_2 value_2 ... key_N value_N  filler ...  query_key

The model must output the value associated with `query_key`, which appeared
somewhere in the streamed document.  Values never appear at the query
position, so the answer has to come from state written at read time.

Palimpsest streams the document through a fixed-size fast-weight state; the
dense arm recomputes softmax attention over the whole context.  We measure
exact-match accuracy, peak GPU memory and tokens/s as the document grows from
the training length to 100k+ tokens.

Presets
-------
  smoke : tiny CPU-sized pipeline test
  t4    : 10M Palimpsest, 10M dense, 50M dense (default)

The 10M arm gets 5x the steps of the 50M arm under `--equal-flops` (the
equal-compute contract: same FLOPs, not same tokens).

Vocabulary size matters: `K` sets how many distinct key (and value) tokens
exist.  With `K=256` the target is a 256-way copy and both arms collapse to
the uniform value marginal (loss -> ln 256) without ever learning the
association.  `K=64` trains the association (Palimpsest -> 1.00 at short
length) while dense still plateaus at the marginal, so the T4 preset uses 64.
`--k` overrides it for experiments.

Usage
-----
  python longdoc_qa.py --preset smoke
  python longdoc_qa.py --preset t4 --fp16 --equal-flops --out runs/longdoc_t4.json
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from t4_experiment import LM, autocast_ctx, make_scaler, peak_mb


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------
PRESETS = {
    "smoke": {
        "K": 64, "FV": 16,
        "N": 8, "F_train": 32, "M": 2,
        "steps": 400, "batch": 16, "lr": 1e-3,
        "lens": [64, 128, 256, 512, 1024],
        "dense_max_len": 1024, "stream_chunk": 512,
        "eval_batch": 8, "eval_batches": 4,
        "arms": {
            "palimpsest10": {"kind": "linear", "d": 64, "h": 4,
                             "layers": 2, "dff": 256},
            "dense10": {"kind": "softmax", "d": 64, "h": 4,
                        "layers": 2, "dff": 256},
            "dense50": {"kind": "softmax", "d": 96, "h": 4,
                        "layers": 2, "dff": 384},
        },
    },
    "t4": {
        # K is the number of distinct key (and value) tokens.  K=256 makes the
        # output a 256-way copy, and both arms collapse to the uniform value
        # marginal (loss -> ln K) and never learn the association.  K=64 keeps
        # the task a genuine 32-fact associative recall while being learnable.
        "K": 64, "FV": 32,
        "N": 32, "F_train": 256, "M": 4,
        "steps": 4000, "batch": 16, "lr": 1e-3,
        "lens": [256, 512, 1024, 4096, 16384, 65536, 262144, 1048576],
        "dense_max_len": 16384, "stream_chunk": 4096,
        "eval_batch": 4, "eval_batches": 8,
        "arms": {
            "palimpsest10": {"kind": "linear", "d": 448, "h": 7,
                             "layers": 4, "dff": 1792},
            "dense10": {"kind": "softmax", "d": 448, "h": 7,
                        "layers": 4, "dff": 1792},
            "dense50": {"kind": "softmax", "d": 768, "h": 12,
                        "layers": 7, "dff": 3072},
        },
    },
}


def est_params(cfg, vocab):
    d, L = cfg["d"], cfg["layers"]
    return 2 * vocab * d + L * (12 * d * d + 4 * d) + 2 * d


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def fill_base(K):
    return 2 * K


def vocab_size(K, FV):
    return 2 * K + FV


def _base_batch(B, N, K, gen, device):
    keys = torch.argsort(
        torch.rand(B, K, generator=gen, device=device), dim=1)[:, :N]
    vals = torch.randint(K, 2 * K, (B, N), generator=gen, device=device)
    return keys, vals


def make_train_batch(B, N, F, M, K, FV, gen, device):
    """Pairs, filler, then M query keys; supervise each query value."""
    keys, vals = _base_batch(B, N, K, gen, device)
    qidx = torch.argsort(
        torch.rand(B, N, generator=gen, device=device), dim=1)[:, :M]
    qkeys = keys.gather(1, qidx)
    qvals = vals.gather(1, qidx)

    T = 2 * N + F + 2 * M
    full = torch.empty(B, T, dtype=torch.long, device=device)
    full[:, 0:2 * N:2] = keys
    full[:, 1:2 * N:2] = vals
    if F:
        full[:, 2 * N:2 * N + F] = (
            fill_base(K) + torch.randint(0, FV, (B, F),
                                         generator=gen, device=device))
    full[:, 2 * N + F::2] = qkeys
    full[:, 2 * N + F + 1::2] = qvals

    x, y = full[:, :-1], full[:, 1:]
    mask = torch.zeros(B, T - 1, dtype=torch.bool, device=device)
    mask[:, 2 * N + F:2 * N + F + 2 * M:2] = True
    return x, y, mask


def make_eval_batch(B, N, F, K, FV, gen, device):
    """One query at the end; x ends with the query key, y is its value."""
    keys, vals = _base_batch(B, N, K, gen, device)
    qidx = torch.randint(0, N, (B,), generator=gen, device=device)
    qkeys = keys.gather(1, qidx[:, None]).squeeze(1)
    qvals = vals.gather(1, qidx[:, None]).squeeze(1)

    T = 2 * N + F + 2
    full = torch.empty(B, T, dtype=torch.long, device=device)
    full[:, 0:2 * N:2] = keys
    full[:, 1:2 * N:2] = vals
    if F:
        full[:, 2 * N:2 * N + F] = (
            fill_base(K) + torch.randint(0, FV, (B, F),
                                         generator=gen, device=device))
    full[:, 2 * N + F] = qkeys
    full[:, 2 * N + F + 1] = qvals
    return full[:, :-1], qvals


def make_query(B, N, K, gen, device):
    """The streaming form: pairs, one query key, its value."""
    keys, vals = _base_batch(B, N, K, gen, device)
    qidx = torch.randint(0, N, (B,), generator=gen, device=device)
    qkey = keys.gather(1, qidx[:, None]).squeeze(1)
    qval = vals.gather(1, qidx[:, None]).squeeze(1)
    pair_x = torch.empty(B, 2 * N, dtype=torch.long, device=device)
    pair_x[:, ::2] = keys
    pair_x[:, 1::2] = vals
    return pair_x, qkey, qval


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def eval_dense(model, args, cfg, L, device, gen):
    N, K, FV = args.N, cfg["K"], cfg["FV"]
    F = L - (2 * N + 1)
    if F < 0:
        return {"status": "skipped_len"}
    if L > args.dense_max_len:
        return {"status": "skipped_dense"}

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    correct = total = 0
    try:
        with torch.no_grad(), autocast_ctx(args.fp16 and device == "cuda"):
            for _ in range(args.eval_batches):
                x, y = make_eval_batch(
                    args.eval_batch, N, F, K, FV, gen, device)
                pred = model(x)[:, -1].argmax(-1)
                correct += (pred == y).sum().item()
                total += y.numel()
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            if device == "cuda":
                torch.cuda.empty_cache()
            return {"status": "oom", "peak_mb": peak_mb(device)}
        raise
    dt = time.time() - t0
    return {"status": "ok", "acc": correct / total,
            "peak_mb": peak_mb(device),
            "tok_s": total * L / max(1e-9, dt), "sec": dt}


def eval_stream(model, args, cfg, L, device, gen):
    N, K, FV = args.N, cfg["K"], cfg["FV"]
    F = L - (2 * N + 1)
    if F < 0:
        return {"status": "skipped_len"}
    if L > args.max_len:
        return {"status": "skipped_max_len"}

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    correct = total = 0
    B = args.eval_batch
    with torch.no_grad(), autocast_ctx(args.fp16 and device == "cuda"):
        for _ in range(args.eval_batches):
            pair_x, qkey, qval = make_query(B, N, K, gen, device)
            _, states = model.forward_stream(
                pair_x, None, return_logits=False)

            remaining = F
            while remaining > 0:
                c = min(args.stream_chunk, remaining)
                fill = fill_base(K) + torch.randint(
                    0, FV, (B, c), generator=gen, device=device)
                _, states = model.forward_stream(
                    fill, states, return_logits=False)
                remaining -= c

            logits, _ = model.forward_stream(
                qkey.unsqueeze(1), states, last_only=True,
                return_logits=True)
            pred = logits[:, -1].argmax(-1)
            correct += (pred == qval).sum().item()
            total += B
    dt = time.time() - t0
    return {"status": "ok", "acc": correct / total,
            "peak_mb": peak_mb(device),
            "tok_s": total * L / max(1e-9, dt), "sec": dt}


def eval_length(model, args, cfg, L, device, gen, kind):
    if kind == "softmax":
        return eval_dense(model, args, cfg, L, device, gen)
    return eval_stream(model, args, cfg, L, device, gen)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def retention_stats(model, cfg, args, device):
    """Learned gate/write means and the implied retention horizon."""
    if cfg["kind"] != "linear":
        return None
    gen = torch.Generator(device=device).manual_seed(7)
    B = 8
    L = min(args.F_train, 2048)
    fill = fill_base(cfg["K"]) + torch.randint(
        0, cfg["FV"], (B, L), generator=gen, device=device)
    stats = []
    with torch.no_grad():
        h = model.E(fill)
        for b in model.blocks:
            g = torch.sigmoid(b.attn.wg(b.ln1(h))).mean((0, 1))
            w = torch.sigmoid(b.attn.ww(b.ln1(h))).mean((0, 1))
            gmax = float(g.max())
            stats.append({
                "gate_mean": float(g.mean()),
                "gate_min": float(g.min()),
                "gate_max": gmax,
                "filler_write_mean": float(w.mean()),
                "horizon_tokens": 1.0 / max(1e-9, 1.0 - gmax),
            })
    return stats


def train_arm(arm, cfg, args, presets, vocab, device, seed=0):
    kind = cfg["kind"]
    steps = args.steps
    if args.equal_flops:
        max_p = max(est_params(c, vocab) for c in presets["arms"].values())
        steps = max(1, round(args.steps * max_p / est_params(cfg, vocab)))

    torch.manual_seed(seed)
    model = LM(vocab, cfg["d"], cfg["h"], cfg["layers"], cfg["dff"], kind,
               max_T=args.max_len, chunk=args.chunk, use_pos=False,
               rope=(kind == "softmax")).to(device)
    if kind == "linear":
        for b in model.blocks:
            b.attn.wg.bias.data.fill_(args.gate_bias)
            b.attn.ww.bias.data.fill_(args.write_bias)

    n = sum(p.numel() for p in model.parameters())
    state_kb = (cfg["layers"] * cfg["h"] * (cfg["d"] // cfg["h"]) ** 2
                * 4 / 1024) if kind == "linear" else None
    print(f"\n[{arm}] kind={kind} params={n:,} steps={steps}"
          + (f" state={state_kb:.0f}KB" if state_kb else ""))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    scaler = make_scaler(args.fp16 and device == "cuda")
    gen = torch.Generator(device=device).manual_seed(seed + 1000)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    T_train = 2 * args.N + args.F_train + 2 * args.M - 1
    t0 = time.time()
    tokens = 0
    loss = None
    for step in range(steps):
        # Deep/wide arms get stuck at the uniform value marginal when trained
        # on long filler from step 0 (see FINDINGS.md).  A short ramp from 0 to
        # F_train lets them learn the retrieval circuit; random filler after
        # that hardens it against noise (and is what gave the best long-context
        # smoke result).  `--random-f` restores the old from-step-0 behaviour.
        # Both arms get the same schedule; otherwise the substrate comparison
        # is confounded by the curriculum.
        use_stair = args.f_staircase
        use_ramp = args.f_curriculum
        use_ramp_random = args.ramp_random or (
            args.auto_curriculum and not (
                args.random_f or args.f_staircase or args.f_curriculum))
        use_random = args.random_f
        if use_stair:
            stages = []
            v = 8
            while v < args.F_train:
                stages.append(v)
                v *= 2
            stages.append(args.F_train)
            idx = min(len(stages) - 1, int(step / max(1, steps / len(stages))))
            Ffill = stages[idx]
        elif use_ramp:
            frac = min(1.0, step / max(1.0, 0.7 * steps))
            Ffill = int(args.F_train * frac)
        elif use_ramp_random:
            rwarm = max(1, int(args.ramp_frac * steps))
            if step < rwarm:
                Ffill = int(args.F_train * step / rwarm)
            else:
                Ffill = int(torch.randint(0, args.F_train + 1, (1,)).item())
        elif use_random:
            Ffill = int(torch.randint(0, args.F_train + 1, (1,)).item())
        else:
            Ffill = args.F_train
        # Grow the number of facts from 2 to N early.  At small N the read has
        # few distractors, so even deep/wide arms learn the association instead
        # of collapsing to the uniform value marginal; the facts then grow
        # while the retrieval circuit is already in place.
        n_cur, m_cur = args.N, args.M
        if args.n_curriculum:
            nfrac = min(1.0, step / max(1.0, args.n_ramp_frac * steps))
            floor = min(2, args.N)
            n_cur = max(floor, int(floor + (args.N - floor) * nfrac))
            m_cur = min(args.M, n_cur)
        x, y, mask = make_train_batch(
            args.batch, n_cur, Ffill, m_cur,
            cfg["K"], cfg["FV"], gen, device)
        with autocast_ctx(args.fp16 and device == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        tokens += args.batch * x.shape[1]
        if step % args.log_every == 0 or step == steps - 1:
            with torch.no_grad():
                pred = logits[mask].argmax(-1)
                acc = (pred == y[mask]).float().mean().item()
            print(f"  step {step:6d}/{steps}  loss {loss.item():.3f}  "
                  f"batch_acc {acc:.2f}  {time.time()-t0:.0f}s")

    train_peak = peak_mb(device)
    train_s = time.time() - t0
    print(f"  {tokens/max(1e-9, train_s):,.0f} tok/s  "
          f"peak {train_peak:.0f} MB  {train_s:.0f}s")

    save_path = ""
    if args.save:
        save_path = f"{args.save}_{arm}_s{seed}.pt"
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(), "cfg": cfg,
                    "args": vars(args)}, save_path)
        print(f"  saved {save_path}")

    retention = retention_stats(model, cfg, args, device)
    if retention:
        for i, s in enumerate(retention):
            print(f"  retention L{i}: gate mean {s['gate_mean']:.6f} "
                  f"[{s['gate_min']:.6f}, {s['gate_max']:.6f}]  "
                  f"filler write {s['filler_write_mean']:.4f}  "
                  f"horizon ~{s['horizon_tokens']:,.0f} tok")

    # Training-length accuracy (a sanity check, not the headline).
    L_train = 2 * args.N + args.F_train + 1
    train_eval = eval_length(model, args, cfg, L_train, device, gen, kind)
    print(f"  train-length acc ({L_train} tok): "
          f"{train_eval.get('acc', train_eval['status'])}")
    if kind == "linear" and train_eval.get("acc", 1.0) < 0.5:
        print("  WARNING: the linear arm did not learn even the training "
              "length. The long-context table below is measuring an "
              "untrained model. If K > 96, re-run with --k 64.")

    evals = []
    for L in args.lens:
        m = eval_length(model, args, cfg, L, device, gen, kind)
        evals.append({"L": L, **m})
        if m["status"] == "ok":
            print(f"  L={L:7d}  acc {m['acc']:.2f}  "
                  f"peak {m['peak_mb']:.0f}MB  {m['tok_s']:,.0f} tok/s")
        else:
            print(f"  L={L:7d}  {m['status']}")

    return {
        "arm": arm, "kind": kind, "seed": seed,
        "d": cfg["d"], "h": cfg["h"], "layers": cfg["layers"],
        "dff": cfg["dff"], "params": n, "state_kb": state_kb,
        "steps": steps, "T_train": T_train, "tokens": tokens,
        "train_loss": loss.item(), "train_s": train_s,
        "train_peak_mb": train_peak,
        "train_tok_s": tokens / max(1e-9, train_s),
        "train_eval": train_eval,
        "evals": evals,
        "save_path": save_path,
        "retention": retention,
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_table(results):
    lens = [e["L"] for e in results[0]["evals"]]
    print("\n=== exact-match accuracy vs streamed document length ===")
    hdr = f"{'arm':16} {'params':>11} {'state':>8} " + " ".join(
        f"{L:>8}" for L in lens)
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        state = f"{r['state_kb']:.0f}KB" if r["state_kb"] else "O(T)"
        cols = []
        for e in r["evals"]:
            if e["status"] == "ok":
                cols.append(f"{e['acc']:>8.2f}")
            elif e["status"] == "oom":
                cols.append(f"{'OOM':>8}")
            else:
                cols.append(f"{'-':>8}")
        print(f"{r['arm']:16} {r['params']:>11,} {state:>8} " + " ".join(cols))

    print("\n=== peak GPU memory (MB) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        state = f"{r['state_kb']:.0f}KB" if r["state_kb"] else "O(T)"
        cols = []
        for e in r["evals"]:
            if e["status"] == "ok":
                cols.append(f"{e['peak_mb']:>8.0f}")
            else:
                cols.append(f"{'-':>8}")
        print(f"{r['arm']:16} {r['params']:>11,} {state:>8} " + " ".join(cols))


def markdown(results):
    lens = [e["L"] for e in results[0]["evals"]]
    lines = []
    lines.append("| arm | params | state | " + " | ".join(
        f"{L:,} tok" for L in lens) + " |")
    lines.append("|---|---|---|" + "---|" * len(lens))
    for r in results:
        state = f"{r['state_kb']:.0f} KB" if r["state_kb"] else "O(T)"
        cols = []
        for e in r["evals"]:
            cols.append(f"{e['acc']:.2f}" if e["status"] == "ok"
                        else ("OOM" if e["status"] == "oom" else "—"))
        lines.append(f"| {r['arm']} | {r['params']:,} | {state} | "
                     + " | ".join(cols) + " |")
    return "\n".join(lines)


def summarize(results):
    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    summary = {}
    for arm, rs in by_arm.items():
        lens = [e["L"] for e in rs[0]["evals"]]
        entry = {"params": rs[0]["params"], "state_kb": rs[0]["state_kb"],
                 "seeds": len(rs), "acc": {}}
        for L in lens:
            vals = [e["acc"] for r in rs for e in r["evals"]
                    if e["L"] == L and e["status"] == "ok"]
            if vals:
                m = sum(vals) / len(vals)
                s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
                entry["acc"][str(L)] = {"mean": m, "std": s, "n": len(vals)}
        summary[arm] = entry
    return summary


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="t4")
    ap.add_argument("--arms", default="",
                    help="comma-separated subset of preset arms")
    ap.add_argument("--steps", type=int, default=0,
                    help="steps for the largest arm (0 = preset default)")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--stream-chunk", type=int, default=0)
    ap.add_argument("--dense-max-len", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=0)
    ap.add_argument("--eval-batches", type=int, default=0)
    ap.add_argument("--lens", default="",
                    help="comma-separated input lengths")
    ap.add_argument("--n-facts", type=int, default=0,
                    help="override preset N (facts per document)")
    ap.add_argument("--k", type=int, default=0,
                    help="override preset K (distinct key/value tokens). Large "
                         "K makes the output a K-way copy and can stall at the "
                         "uniform marginal; K=64 is verified to train.")
    ap.add_argument("--fv", type=int, default=0,
                    help="override preset FV (filler-vocabulary size)")
    ap.add_argument("--f-train", type=int, default=0,
                    help="override preset filler tokens during training")
    ap.add_argument("--m-queries", type=int, default=0,
                    help="override preset supervised queries per document")
    ap.add_argument("--random-f", action="store_true",
                    help="sample the filler length per step (0..F_train); a "
                         "cheap curriculum that stops filler writes drowning "
                         "the fact signal early in training")
    ap.add_argument("--f-curriculum", action="store_true",
                    help="grow the filler length linearly to F_train (no "
                         "random phase)")
    ap.add_argument("--ramp-random", action="store_true",
                    help="ramp filler 0->F_train, then sample random filler "
                         "(the default)")
    ap.add_argument("--ramp-frac", type=float, default=0.2,
                    help="fraction of steps spent ramping before the random "
                         "phase in --ramp-random")
    ap.add_argument("--n-curriculum", dest="n_curriculum",
                    action="store_true", default=True,
                    help="grow the fact count 2->N over the first "
                         "--n-ramp-frac of steps")
    ap.add_argument("--no-n-curriculum", dest="n_curriculum",
                    action="store_false")
    ap.add_argument("--n-ramp-frac", type=float, default=0.5,
                    help="fraction of steps spent growing the fact count")
    ap.add_argument("--f-staircase", action="store_true",
                    help="train at 8,16,...,F_train filler lengths in stages")
    ap.add_argument("--layers", type=int, default=0,
                    help="override preset layer count (debugging)")
    ap.add_argument("--auto-curriculum", dest="auto_curriculum",
                    action="store_true", default=True,
                    help="ramp+random filler, identical for both arms")
    ap.add_argument("--no-auto-curriculum", dest="auto_curriculum",
                    action="store_false")
    ap.add_argument("--max-len", type=int, default=1_200_000)
    ap.add_argument("--gate-bias", type=float, default=10.0,
                    help="initial retention-gate bias for the linear arm")
    ap.add_argument("--write-bias", type=float, default=0.0,
                    help="initial write-gate bias for the linear arm.  -4 "
                         "(write=0.018) starves the read signal and makes "
                         "deep/wide arms collapse to the uniform value "
                         "marginal; 0 (write=0.5) trains and also improves "
                         "short-context recall in the smoke")
    ap.add_argument("--equal-flops", dest="equal_flops", action="store_true",
                    default=True)
    ap.add_argument("--no-equal-flops", dest="equal_flops",
                    action="store_false")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--save", default="",
                    help="prefix for saved model checkpoints")
    args = ap.parse_args()

    preset = PRESETS[args.preset]
    args.K = args.k or preset["K"]
    args.FV = args.fv or preset["FV"]
    if args.K > 96:
        print(f"WARNING: K={args.K} makes the target a {args.K}-way copy. "
              f"This recipe collapses to the uniform value marginal above "
              f"K~96; use --k 64 for a run that trains.")
    args.N = args.n_facts or preset["N"]
    args.F_train = args.f_train or preset["F_train"]
    args.M = args.m_queries or preset["M"]
    args.steps = args.steps or preset["steps"]
    args.batch = args.batch or preset["batch"]
    args.lr = args.lr or preset["lr"]
    args.stream_chunk = args.stream_chunk or preset["stream_chunk"]
    args.dense_max_len = args.dense_max_len or preset["dense_max_len"]
    args.eval_batch = args.eval_batch or preset["eval_batch"]
    args.eval_batches = args.eval_batches or preset["eval_batches"]
    args.lens = ([int(v) for v in args.lens.split(",") if v]
                 if args.lens else preset["lens"])
    arms = (args.arms.split(",") if args.arms
            else list(preset["arms"]))
    vocab = vocab_size(args.K, args.FV)
    seeds = [int(s) for s in args.seeds.split(",") if s]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"preset={args.preset} device={device} fp16={args.fp16} "
          f"equal_flops={args.equal_flops} seeds={seeds}")
    print(f"vocab={vocab} N={args.N} F_train={args.F_train} M={args.M} "
          f"batch={args.batch} lens={args.lens}")
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"gpu={torch.cuda.get_device_name(0)}  {p.total_memory/1e9:.1f}GB")
    print("arms:")
    arm_cfgs = {}
    for a in arms:
        arm_cfgs[a] = {**preset["arms"][a],
                       "K": args.K, "FV": args.FV}
        if args.layers:
            arm_cfgs[a]["layers"] = args.layers
        print(f"  {a:16} {preset['arms'][a]}  "
              f"~{est_params(arm_cfgs[a], vocab):,} params")

    results = []
    for seed in seeds:
        for arm in arms:
            results.append(train_arm(
                arm, arm_cfgs[arm], args, preset, vocab, device, seed))

    print_table(results)
    md = markdown(results)
    print("\n" + md)
    summary = summarize(results)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "results": results,
                       "summary": summary, "markdown": md}, f, indent=2)
        print(f"\nwrote {args.out}")
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
