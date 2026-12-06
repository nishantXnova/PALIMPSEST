"""Dense-curriculum probe: find a setup where a softmax arm learns the
key->value associative recall that the linear (Palimpsest) arm solves.

This is a diagnostic, not a shipped path.  It trains a dense LM on the exact
task from `longdoc_qa.py` (same ``make_train_batch`` / ``make_eval_batch``) and
reports training-length and extrapolation accuracy.  Run on CPU:

    python dense_curriculum_probe.py --only base
    python dense_curriculum_probe.py --suite quick

Each config prints one RESULT line: params + exact-match accuracy at filler
lengths 0, F_train and 2*F_train (the last is extrapolation).
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F

from t4_experiment import LM
from longdoc_qa import make_train_batch, make_eval_batch


def curriculum_F(step, steps, f_train, mode, ramp_frac=0.2):
    if mode == "const":
        return f_train
    if mode == "none":            # no filler at all
        return 0
    if mode == "random":
        return int(torch.randint(0, f_train + 1, (1,)).item())
    if mode == "ramp_random":
        rw = max(1, int(ramp_frac * steps))
        if step < rw:
            return int(f_train * step / rw)
        return int(torch.randint(0, f_train + 1, (1,)).item())
    if mode == "stair":
        stages, v = [], 8
        while v < f_train:
            stages.append(v)
            v *= 2
        stages.append(f_train)
        idx = min(len(stages) - 1, int(step / max(1, steps / len(stages))))
        return stages[idx]
    raise ValueError(mode)


@torch.no_grad()
def eval_at(model, N, F, K, FV, device, gen, batch=32, iters=4):
    correct = total = 0
    for _ in range(iters):
        x, y = make_eval_batch(batch, N, F, K, FV, gen, device)
        pred = model(x)[:, -1].argmax(-1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


def run(name, d=64, h=4, layers=4, dff=256, K=64, FV=16, N=8, F_train=32,
        M=2, batch=16, steps=800, lr=1e-3, wd=0.01, cur="ramp_random",
        n_cur=True, n_ramp_frac=0.5, ramp_frac=0.2, rope=True, use_pos=False,
        warmup=0.0, clip=1.0, log_every=200, seed=0, device="cpu", evals=None):
    torch.manual_seed(seed)
    vocab = 2 * K + FV
    model = LM(vocab, d, h, layers, dff, "softmax", max_T=16384,
               use_pos=use_pos, rope=rope).to(device)
    n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def lr_lambda(s):
        w = int(warmup * steps)
        if w > 0 and s < w:
            return (s + 1) / w
        span = max(1, steps - w)
        return 0.5 * (1.0 + math.cos(math.pi * (s - w) / span))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    t0 = time.time()
    loss = None
    for step in range(steps):
        Ff = curriculum_F(step, steps, F_train, cur, ramp_frac)
        n_cur_now, m_cur = N, M
        if n_cur:
            nf = min(1.0, step / max(1.0, n_ramp_frac * steps))
            floor = min(2, N)
            n_cur_now = max(floor, int(floor + (N - floor) * nf))
            m_cur = min(M, n_cur_now)
        x, y, mask = make_train_batch(
            batch, n_cur_now, Ff, m_cur, K, FV, gen, device)
        logits = model(x)
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
            print(f"  [{name}] {step:5d}/{steps} loss {loss.item():.3f} "
                  f"acc {acc:.2f} {time.time()-t0:.0f}s", flush=True)
    evals = evals if evals is not None else [0, F_train, 2 * F_train]
    res = {F0: eval_at(model, N, F0, K, FV, device, gen) for F0 in evals}
    print(f"RESULT {name}: params={n:,} "
          + " ".join(f"F{F0}={res[F0]:.3f}" for F0 in evals)
          + f" {time.time()-t0:.0f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# decoupled key/value alphabet probe
# ---------------------------------------------------------------------------
def _pairs_kk(B, N, KK, KV, gen, device, kk_cur=None):
    """Keys from [0, kk_cur) (<=KK), values from [KK, KK+KV)."""
    kk = KK if kk_cur is None else kk_cur
    n = min(N, kk)
    keys = torch.argsort(
        torch.rand(B, kk, generator=gen, device=device), dim=1)[:, :n]
    vals = KK + torch.randint(0, KV, (B, n), generator=gen, device=device)
    return keys, vals


def _make_train_kk(B, N, F, M, KK, KV, FV, gen, device, kk_cur=None):
    keys, vals = _pairs_kk(B, N, KK, KV, gen, device, kk_cur)
    n = keys.shape[1]
    m = min(M, n)
    qidx = torch.argsort(
        torch.rand(B, n, generator=gen, device=device), dim=1)[:, :m]
    qkeys, qvals = keys.gather(1, qidx), vals.gather(1, qidx)
    T = 2 * n + F + 2 * m
    full = torch.empty(B, T, dtype=torch.long, device=device)
    full[:, 0:2 * n:2] = keys
    full[:, 1:2 * n:2] = vals
    if F:
        full[:, 2 * n:2 * n + F] = (
            KK + KV + torch.randint(0, FV, (B, F), generator=gen, device=device))
    full[:, 2 * n + F::2] = qkeys
    full[:, 2 * n + F + 1::2] = qvals
    x, y = full[:, :-1], full[:, 1:]
    mask = torch.zeros(B, T - 1, dtype=torch.bool, device=device)
    mask[:, 2 * n + F:2 * n + F + 2 * m:2] = True
    return x, y, mask


@torch.no_grad()
def _eval_kk(model, N, F, KK, KV, FV, device, gen, batch=32, iters=4):
    correct = total = 0
    for _ in range(iters):
        keys, vals = _pairs_kk(batch, N, KK, KV, gen, device)
        n = keys.shape[1]
        qi = torch.randint(0, n, (batch,), generator=gen, device=device)
        qk = keys.gather(1, qi[:, None])
        qv = vals.gather(1, qi[:, None]).squeeze(1)
        T = 2 * n + F + 2
        full = torch.empty(batch, T, dtype=torch.long, device=device)
        full[:, 0:2 * n:2] = keys
        full[:, 1:2 * n:2] = vals
        if F:
            full[:, 2 * n:2 * n + F] = (
                KK + KV + torch.randint(0, FV, (batch, F),
                                        generator=gen, device=device))
        full[:, 2 * n + F] = qk.squeeze(1)
        full[:, 2 * n + F + 1] = qv
        pred = model(full[:, :-1])[:, -1].argmax(-1)
        correct += (pred == qv).sum().item()
        total += qv.numel()
    return correct / max(1, total)


def run_kk(name, KK=64, KV=64, d=128, h=8, layers=4, dff=512, FV=16, N=8,
           F_train=0, M=8, batch=16, steps=4000, lr=1e-3, wd=0.0,
           rope=True, use_pos=False, warmup=0.05, clip=1.0, log_every=500,
           k_cur=False, seed=0, device="cpu"):
    """Same induction task, but key alphabet (KK) and value alphabet (KV) are
    independent.  Isolates which alphabet the K=8->16 cliff is about, and
    optionally grows the active key subset (kk_cur) as a curriculum."""
    torch.manual_seed(seed)
    vocab = KK + KV + FV
    model = LM(vocab, d, h, layers, dff, "softmax", max_T=16384,
               use_pos=use_pos, rope=rope).to(device)
    n = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def lr_lambda(s):
        w = int(warmup * steps)
        if w > 0 and s < w:
            return (s + 1) / w
        span = max(1, steps - w)
        return 0.5 * (1.0 + math.cos(math.pi * (s - w) / span))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    t0 = time.time()
    for step in range(steps):
        kk_cur = KK
        if k_cur:
            # grow the active key subset 8 -> KK over the first 2/3
            frac = min(1.0, step / max(1.0, (2.0 / 3.0) * steps))
            kk_cur = max(8, int(8 * (KK / 8) ** frac))
        x, y, mask = _make_train_kk(
            batch, N, F_train, M, KK, KV, FV, gen, device, kk_cur)
        logits = model(x)
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
            print(f"  [{name}] {step:5d}/{steps} kk={kk_cur:2d} "
                  f"loss {loss.item():.3f} acc {acc:.2f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    acc = _eval_kk(model, N, F_train, KK, KV, FV, device, gen)
    print(f"RESULT {name}: KK={KK} KV={KV} kcur={k_cur} "
          f"acc={acc:.3f} {time.time()-t0:.0f}s", flush=True)
    return acc


# ---------------------------------------------------------------------------
# suites
# ---------------------------------------------------------------------------
def quick(device):
    """Isolate the failure: no filler, lower lr, more queries, abs positions."""
    common = dict(d=64, h=4, layers=4, dff=256, N=8, F_train=32, M=2,
                  batch=16, steps=700, device=device)
    cfg = {
        # baseline = the recipe that collapses in the T4 run
        "base": dict(common),
        # no filler: purest associative recall. If this fails, it's not noise.
        "nofill": {**common, "cur": "none"},
        # lower lr + warmup: the marginal is a strong attractor at lr 1e-3
        "lr3e4": {**common, "lr": 3e-4, "warmup": 0.05},
        "lr1e4": {**common, "lr": 1e-4, "warmup": 0.05},
        # more supervised queries per document
        "m8": {**common, "M": 8},
        "nofill_m8_lr3e4": {**common, "cur": "none", "M": 8, "lr": 3e-4,
                            "warmup": 0.05},
        # absolute learned positions instead of RoPE
        "abspos": {**common, "rope": False, "use_pos": True},
    }
    return cfg


def debug(device):
    """Sanity + controlled configs: can dense learn the task at all?"""
    common = dict(batch=16, device=device, lr=1e-3, n_cur=False)
    return {
        # trivially small: if this cannot reach ~1.0, the harness is wrong
        "tiny": {**common, "d": 64, "h": 4, "layers": 2, "dff": 256,
                 "K": 4, "FV": 4, "N": 2, "F_train": 0, "M": 2,
                 "steps": 400, "cur": "none", "evals": [0, 8, 16]},
        "tiny4": {**common, "d": 64, "h": 4, "layers": 4, "dff": 256,
                  "K": 8, "FV": 8, "N": 4, "F_train": 0, "M": 4,
                  "steps": 600, "cur": "none", "evals": [0, 16, 32]},
        # full key space, no filler, constant N, wider model
        "n8_nocur_nofill": {**common, "d": 128, "h": 8, "layers": 4,
                            "dff": 512, "K": 64, "FV": 16, "N": 8,
                            "F_train": 0, "M": 8, "steps": 1200,
                            "cur": "none", "evals": [0, 32, 64]},
        # same but constant filler, no curriculum at all
        "n8_const_nocur": {**common, "d": 128, "h": 8, "layers": 4,
                           "dff": 512, "K": 64, "FV": 16, "N": 8,
                           "F_train": 32, "M": 8, "steps": 1200,
                           "cur": "const", "evals": [0, 32, 64]},
    }


def scaling(device):
    """Where does it break: key-space size K, or number of facts N?"""
    common = dict(batch=16, device=device, lr=1e-3, n_cur=False, cur="none",
                  F_train=0, d=128, h=8, layers=4, dff=512, steps=1200)
    return {
        "k8_n4": {**common, "K": 8, "FV": 8, "N": 4, "M": 4},
        "k64_n4": {**common, "K": 64, "FV": 16, "N": 4, "M": 4},
        "k8_n8": {**common, "K": 8, "FV": 8, "N": 8, "M": 8},
        "k16_n8": {**common, "K": 16, "FV": 8, "N": 8, "M": 8},
        "k32_n8": {**common, "K": 32, "FV": 16, "N": 8, "M": 8},
        "k64_n8": {**common, "K": 64, "FV": 16, "N": 8, "M": 8},
    }


def k64fix(device):
    """At the hard K=64, N=8: what unlocks key matching?"""
    common = dict(batch=16, device=device, K=64, FV=16, N=8, F_train=0,
                  M=8, n_cur=False, cur="none", steps=1200)
    return {
        "rope": {**common, "d": 128, "h": 8, "layers": 4, "dff": 512},
        "abspos": {**common, "d": 128, "h": 8, "layers": 4, "dff": 512,
                   "rope": False, "use_pos": True},
        "nopos": {**common, "d": 128, "h": 8, "layers": 4, "dff": 512,
                  "rope": False, "use_pos": False},
        "deep6": {**common, "d": 128, "h": 8, "layers": 6, "dff": 512},
        "wide256": {**common, "d": 256, "h": 16, "layers": 4, "dff": 768},
        "lr3e4_w": {**common, "d": 128, "h": 8, "layers": 4, "dff": 512,
                    "lr": 3e-4, "warmup": 0.1, "steps": 2000},
    }


def longrun(device):
    """Escape the value-marginal local min: more steps, higher lr, no decay."""
    common = dict(d=128, h=8, layers=4, dff=512, K=64, FV=16, N=8,
                  F_train=0, M=8, n_cur=False, cur="none", batch=32,
                  device=device)
    return {
        # budget, not capacity?  long constant run at the stable lr
        "k64_long": {**common, "lr": 1e-3, "wd": 0.0, "steps": 6000},
        # lower lr was worse -> push lr up to shake out the flat minimum
        "k64_long_lr3e3": {**common, "lr": 3e-3, "wd": 0.0,
                           "warmup": 0.05, "steps": 6000},
        # more matching subspaces (16 heads of 8) at the same width
        "k64_long_h16": {**common, "h": 16, "lr": 3e-3, "wd": 0.0,
                         "warmup": 0.05, "steps": 6000},
        # control: does the easier K=16 also need the long budget?
        "k16_long": {**common, "K": 16, "FV": 8, "lr": 3e-3, "wd": 0.0,
                     "warmup": 0.05, "steps": 6000},
    }


def decouple(device):
    """K controls the key alphabet AND the value alphabet. Separate them."""
    common = dict(d=128, h=8, layers=4, dff=512, FV=16, N=8, F_train=0,
                  M=8, batch=16, steps=4000, lr=1e-3, wd=0.0,
                  warmup=0.05, device=device)
    return {
        # reference: both alphabets 64 (the failing case)
        "k64_ref": {**common, "KK": 64, "KV": 64},
        # key alphabet 64, value alphabet 8 -> is the OUTPUT space the wall?
        "kv8": {**common, "KK": 64, "KV": 8},
        # key alphabet 8, value alphabet 64 -> is the MATCHING space the wall?
        "kk8": {**common, "KK": 8, "KV": 64},
        # grow the active key subset 8 -> 64 (curriculum over the key alphabet)
        "kcur": {**common, "KK": 64, "KV": 64, "k_cur": True},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite",
                    choices=["quick", "debug", "scaling", "k64fix", "longrun",
                             "decouple"],
                    default="quick")
    ap.add_argument("--only", default="", help="comma-separated config names")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=0, help="override steps")
    args = ap.parse_args()

    suites = {"quick": quick, "debug": debug, "scaling": scaling,
              "k64fix": k64fix, "longrun": longrun, "decouple": decouple}
    cfgs = suites[args.suite](args.device)
    names = ([n for n in args.only.split(",") if n] if args.only
             else list(cfgs))
    runner = run_kk if args.suite == "decouple" else run
    for name in names:
        c = dict(cfgs[name])
        if args.steps:
            c["steps"] = args.steps
        s = time.time()
        runner(name, **c)
        print(f"-- {name} done in {time.time()-s:.0f}s\n", flush=True)


if __name__ == "__main__":
    main()
