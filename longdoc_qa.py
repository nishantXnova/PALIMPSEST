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

Write/retention controls
------------------------
The Hebbian state accumulates filler writes and decays early facts, which caps
long-context recall at ~8K even after the task is learned perfectly.  Two
optional auxiliary losses fix the two leaks directly:

  --filler-write-penalty  push the write gate to ~0 on every non-value token,
                          so the state is a sum of the key/value facts only.
  --retention-penalty     push the retention gate to 1, so those facts never
                          decay however long the filler gets.

Both have a warmup fraction so the recall circuit forms before the pressure
ramps up.  They default to 0 (off), so the baseline recipe is unchanged.

A more reliable alternative is a two-stage recipe: train the read as usual,
then run `--gate-calib-steps N` to freeze the checkpoint and fit *only* the
write gates to token roles (value vs non-value), optionally with
`--no-forget` to pin the retention gate at 1.  The read cannot regress, and
the state becomes a clean sum of the facts at any document length.

Usage
-----
  python longdoc_qa.py --preset smoke
  python longdoc_qa.py --preset t4 --fp16 --equal-flops --out runs/longdoc_t4.json
"""

import argparse
import json
import math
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
        # The wide softmax arm diverges at lr=1e-3 (it fails even the
        # curriculum's easy 2-fact start; see FINDINGS.md).  lr=3e-4 is the
        # largest value that trains it at d=448, so the dense arms get their
        # own tuned rate instead of inheriting the linear arm's 1e-3.  Both
        # arms are still compared at equal FLOPs.
        "dense_lr": 3e-4,
        "chunk": 128,
        "lens": [256, 512, 1024, 4096, 16384, 65536, 262144, 1048576],
        "dense_max_len": 16384, "stream_chunk": 8192,
        "eval_batch": 8, "eval_batches": 4,
        "arms": {
            "palimpsest10": {"kind": "linear", "d": 448, "h": 7,
                             "layers": 4, "dff": 1792},
            "dense10": {"kind": "softmax", "d": 448, "h": 7,
                        "layers": 4, "dff": 1792},
            "dense50": {"kind": "softmax", "d": 768, "h": 12,
                        "layers": 7, "dff": 3072},
        },
    },
    "100m": {
        # ~96.6M params per arm at the t4 task (K=64, FV=32).  Both arms have
        # the same width/depth and the same parameter count to within ~0.2%;
        # --equal-flops holds params x batch x steps constant between them.
        # Batch is halved from t4 to keep a 100M step inside a 15 GB T4.
        "K": 64, "FV": 32,
        "N": 32, "F_train": 256, "M": 4,
        "steps": 3000, "batch": 8, "lr": 1e-3,
        "dense_lr": 2e-4,
        "chunk": 128,
        "lens": [256, 512, 1024, 4096, 16384, 65536, 262144, 1048576],
        "dense_max_len": 16384, "stream_chunk": 8192,
        "eval_batch": 4, "eval_batches": 4,
        "arms": {
            "palimpsest100": {"kind": "linear", "d": 896, "h": 14,
                              "layers": 10, "dff": 3584},
            "dense100": {"kind": "softmax", "d": 896, "h": 14,
                         "layers": 10, "dff": 3584},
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


def _base_batch(B, N, K, gen, device, kk=None):
    # `kk` restricts the *active* key alphabet to [0, kk) during a curriculum
    # while keeping the model's full vocab (values stay in [K, 2K)).  A small
    # active key set is what lets a dense arm form the induction circuit; it
    # then generalises as kk grows to K (see FINDINGS.md).
    kk = K if kk is None else max(1, min(int(kk), K))
    n = min(N, kk)
    keys = torch.argsort(
        torch.rand(B, kk, generator=gen, device=device), dim=1)[:, :n]
    vals = torch.randint(K, 2 * K, (B, n), generator=gen, device=device)
    return keys, vals


def make_train_batch(B, N, F, M, K, FV, gen, device, kk=None):
    """Pairs, filler, then M query keys; supervise each query value.

    `kk` (optional) is the active key-alphabet size for the key curriculum.
    The number of pairs is clamped to the active alphabet, so an early
    curriculum naturally uses fewer facts as well as fewer keys."""
    keys, vals = _base_batch(B, N, K, gen, device, kk)
    n = keys.shape[1]
    m = min(M, n)
    qidx = torch.argsort(
        torch.rand(B, n, generator=gen, device=device), dim=1)[:, :m]
    qkeys = keys.gather(1, qidx)
    qvals = vals.gather(1, qidx)

    T = 2 * n + F + 2 * m
    full = torch.empty(B, T, dtype=torch.long, device=device)
    full[:, 0:2 * n:2] = keys
    full[:, 1:2 * n:2] = vals
    if F:
        full[:, 2 * n:2 * n + F] = (
            fill_base(K) + torch.randint(0, FV, (B, F),
                                         generator=gen, device=device))
    full[:, 2 * n + F::2] = qkeys
    full[:, 2 * n + F + 1::2] = qvals

    x, y = full[:, :-1], full[:, 1:]
    mask = torch.zeros(B, T - 1, dtype=torch.bool, device=device)
    mask[:, 2 * n + F:2 * n + F + 2 * m:2] = True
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
                pair_x, None, return_logits=False,
                chunk=args.ingest_chunk)

            remaining = F
            while remaining > 0:
                c = min(args.stream_chunk, remaining)
                fill = fill_base(K) + torch.randint(
                    0, FV, (B, c), generator=gen, device=device)
                _, states = model.forward_stream(
                    fill, states, return_logits=False,
                    chunk=args.ingest_chunk)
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
def install_hard_write_mask(model, K):
    """Force the write gate to zero at every non-value token.

    Value tokens are ids in `[K, 2K)`.  The model remembers the current token
    ids via an embedding hook, so the same mask works for a full sequence and
    for chunked streaming.  Returns the hooks so the caller can remove them.
    """
    ctx = {"x": None}

    def _remember_ids(_mod, inp, _out):
        ctx["x"] = inp[0]

    def _mask_writes(_mod, _inp, out):
        ids = ctx["x"]
        if ids is None or ids.shape[:2] != out.shape[:2]:
            return out
        keep = (ids >= K) & (ids < 2 * K)
        return out.masked_fill(~keep[:, :, None], -20.0)

    hooks = [model.E.register_forward_hook(_remember_ids)]
    for b in model.blocks:
        hooks.append(b.attn.ww.register_forward_hook(_mask_writes))
    return hooks


def calibrate_write_gates(model, cfg, args, steps, filler, lr, device):
    """Stage 2: fit the token-role selector that multiplies the write gate.

    Stage 1 learns the read but never has to learn *when* to write: at a short
    filler the noise is tolerable and the loss is already zero.  The selector
    `wn` is initialised to ~1, so stage 1 is unchanged.  Here the checkpoint is
    frozen and only `wn` is trained (BCE: value token vs not).  At ~0 on every
    non-value token the fast-weight state becomes a clean sum of the facts,
    whatever the document length; short-context accuracy cannot regress because
    the read circuit is untouched.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.wn.weight.requires_grad_(True)
    model.wn.bias.requires_grad_(True)
    sel_params = [model.wn.weight, model.wn.bias]

    captures = []
    hooks = [model.wn.register_forward_hook(
        lambda _m, _i, out: captures.append(out))]

    opt = torch.optim.Adam(sel_params, lr=lr)
    gen = torch.Generator(device=device).manual_seed(7)
    K = cfg["K"]
    for step in range(steps):
        # Half the batches use a long filler so the selector sees many
        # negatives; the rest sample the full range it will meet at test.
        Ffill = filler if step % 2 == 0 else int(
            torch.randint(0, filler + 1, (1,)).item())
        x, _y, _mask = make_train_batch(
            args.batch, args.N, Ffill, min(args.M, args.N),
            K, cfg["FV"], gen, device)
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
        if step % max(1, steps // 4) == 0 or step == steps - 1:
            with torch.no_grad():
                sel = torch.sigmoid(logit.float())
                acc = ((sel > 0.5)
                       == is_value.unsqueeze(-1)).float().mean()
                print(f"  gate calib {step:4d}/{steps}  "
                      f"v {float(sel[is_value].mean()):.3f} "
                      f"nv {float(sel[~is_value].mean()):.2e} "
                      f"acc {float(acc):.4f}")

    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.requires_grad_(True)


def calibrate_selector_task_loss(model, cfg, args, steps, filler, lr, device):
    """Stage 2: fit *only* the token-role selector on the task loss.

    This is the end-to-end version of `learned_selector.py` on the real
    long-document task: the checkpoint is frozen, no value/non-value label is
    used, and the selector is trained on the same next-token cross-entropy the
    task already optimises.  Long and short filler alternate so the selector
    sees both the failure mode and the easy case.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    model.wn.weight.requires_grad_(True)
    model.wn.bias.requires_grad_(True)
    model.hard_selector = False

    captures = []
    hooks = [model.wn.register_forward_hook(
        lambda _m, _i, out: captures.append(out))]

    opt = torch.optim.Adam([model.wn.weight, model.wn.bias], lr=lr)
    gen = torch.Generator(device=device).manual_seed(7)
    K = cfg["K"]
    for step in range(steps):
        Ffill = filler if step % 2 == 0 else int(
            torch.randint(0, filler + 1, (1,)).item())
        x, y, mask = make_train_batch(
            args.batch, args.N, Ffill, min(args.M, args.N),
            K, cfg["FV"], gen, device)
        captures.clear()
        with autocast_ctx(args.fp16 and device == "cuda"):
            logits = model(x, head_mask=mask)
            loss = F.cross_entropy(logits, y[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 4) == 0 or step == steps - 1:
            with torch.no_grad():
                sel = torch.sigmoid(captures[0].float())
                is_value = (x >= K) & (x < 2 * K)
                acc = ((sel > 0.5)
                       == is_value.unsqueeze(-1)).float().mean()
                print(f"  selector(task) {step:4d}/{steps}  "
                      f"loss {loss.item():.4f}  "
                      f"v {float(sel[is_value].mean()):.3f} "
                      f"nv {float(sel[~is_value].mean()):.2e} "
                      f"acc {float(acc):.4f}")

    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.requires_grad_(True)


def calibrate_selector_threshold(model, cfg, args, device):
    """Pick the hard selector threshold by held-out long-document recall.

    A hard 0/1 deploy mask needs a threshold, and 0.5 is arbitrary: a soft
    tail of ~5% non-value writes is harmless at 1K and fatal at 100K.  The
    selector exists to preserve the task, so score each threshold by the
    task's own exact-match recall on held-out long-filler batches.  That uses
    the query answers, never a value/non-value role label.
    """
    filler = args.selector_threshold_filler or max(8192, 32 * args.F_train)
    model.hard_selector = True
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device).manual_seed(9001)
    K = cfg["K"]
    batches = []
    for _ in range(max(1, args.selector_threshold_batches)):
        batches.append(make_train_batch(
            args.batch, args.N, filler, min(args.M, args.N),
            K, cfg["FV"], gen, device))

    grid = [i / 20 for i in range(1, 20)]
    rows, best = [], (-1.0, 0.5)
    with torch.no_grad():
        for t in grid:
            model.selector_threshold = t
            correct = total = 0
            for x, y, mask in batches:
                with autocast_ctx(args.fp16 and device == "cuda"):
                    logits = model(x, head_mask=mask)
                correct += (logits.argmax(-1) == y[mask]).sum().item()
                total += int(mask.sum())
            acc = correct / max(1, total)
            rows.append((t, acc))
            # On a tie prefer the higher (sparser) threshold: it is safer at
            # lengths beyond the held-out filler.
            if acc >= best[0] - 1e-9:
                best = (acc, t)
    model.selector_threshold = best[1]
    if was_training:
        model.train()
    print(f"  selector threshold {best[1]:.2f} (held-out acc {best[0]:.3f}, "
          f"filler {filler})")
    return {"threshold": best[1], "heldout_acc": best[0], "filler": filler,
            "grid": [{"threshold": t, "acc": acc} for t, acc in rows]}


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
        sel = torch.sigmoid(model.wn(h)) if model.wn is not None else 1.0
        for b in model.blocks:
            hl = b.ln1(h)
            g = torch.sigmoid(b.attn.wg(hl)).mean((0, 1))
            w = (torch.sigmoid(b.attn.ww(hl)) * sel).mean((0, 1))
            gmax = float(g.max())
            stats.append({
                "gate_mean": float(g.mean()),
                "gate_min": float(g.min()),
                "gate_max": gmax,
                "filler_write_mean": float(w.mean()),
                "horizon_tokens": 1.0 / max(1e-9, 1.0 - gmax),
            })
    return stats


def trace_nonfinite(model, x, fp16):
    """Name the first module that produced a non-finite output.

    fp16 overflow fails silently except for the loss, so on the first NaN we
    replay the same batch with hooks and report where it broke.  This is what
    found the two overflow sources fixed so far; it costs nothing unless a NaN
    happens.
    """
    bad = [(n, float(p.detach().abs().max()))
           for n, p in model.named_parameters()
           if not torch.isfinite(p).all()]
    wmax = max((float(p.detach().abs().max()) for p in model.parameters()),
               default=0.0)
    print(f"  [debug] weight_max={wmax:.4g} non-finite params={len(bad)}")
    if bad:
        print("  [debug] first bad params:", bad[:5])
        return

    first = []

    def make_hook(name):
        def fn(mod, inp, out):
            if first:
                return
            t = out[0] if isinstance(out, tuple) else out
            if not torch.is_tensor(t) or t.numel() == 0:
                return
            if not torch.isfinite(t).all():
                xmax = max(
                    (float(i.detach().float().abs().max()) for i in inp
                     if torch.is_tensor(i) and i.numel()), default=0.0)
                first.append((name, type(mod).__name__, xmax,
                              float(t.detach().float().abs().max())))
        return fn

    handles = [m.register_forward_hook(make_hook(n))
               for n, m in model.named_modules()]
    try:
        with torch.no_grad(), autocast_ctx(fp16):
            model(x)
    finally:
        for h in handles:
            h.remove()
    if first:
        name, cls, xmax, omax = first[0]
        print(f"  [debug] first non-finite output: {name} ({cls}) "
              f"input_max={xmax:.4g} output_max={omax:.4g}")
    else:
        print("  [debug] forward finite on replay (input-dependent/transient)")


def train_arm(arm, cfg, args, presets, vocab, device, seed=0):
    kind = cfg["kind"]
    steps = args.steps
    if args.equal_flops:
        # Equal FLOPs = params x batch x steps held constant.  The 10M arms
        # get more steps (fewer params); a larger --batch trades steps for
        # batch so total tokens, and therefore compute, stay fixed.  This
        # makes --batch a pure throughput lever instead of silently doubling
        # the budget.
        max_p = max(est_params(c, vocab) for c in presets["arms"].values())
        steps = max(1, round(args.steps * max_p / est_params(cfg, vocab)
                              * presets["batch"] / args.batch))

    torch.manual_seed(seed)
    model = LM(vocab, cfg["d"], cfg["h"], cfg["layers"], cfg["dff"], kind,
               max_T=args.max_len, chunk=args.chunk, use_pos=False,
               rope=(kind == "softmax"),
               window=(args.window or presets.get("window", 0)),
               selector_shared=args.selector_shared).to(device)
    if kind == "linear":
        for b in model.blocks:
            b.attn.wg.bias.data.fill_(args.gate_bias)
            b.attn.ww.bias.data.fill_(args.write_bias)
        model.selector_ste = bool(getattr(args, "straight_through_selector",
                                          False))
        # The token-role selector starts at ~1, so stage 1 is unchanged.  It
        # is trained in stage 2 unless `--joint-selector` fits it alongside the
        # model; a joint run can freeze it for the first
        # `--joint-selector-warmup` of steps so the read circuit forms first.
        if args.joint_selector:
            # A saturated bias=10 gives sigmoid'(10) ~ 4.5e-5, which starves a
            # jointly trained gate.  Start lower so it can move, and let the
            # model co-adapt to the partially open gate.
            with torch.no_grad():
                model.wn.weight.zero_()
                model.wn.bias.fill_(args.joint_selector_bias)
        sel_from_start = args.joint_selector and args.joint_selector_warmup <= 0
        model.wn.weight.requires_grad_(sel_from_start)
        model.wn.bias.requires_grad_(sel_from_start)

    # Optional selector: penalise the write gate on filler tokens.  The model
    # can learn "filler vocabulary -> do not write", which is a rule that
    # transfers to filler lengths never seen in training.  Without it, training
    # at F=256 never has to close the gate and the state drowns at long range.
    w_captures, write_hooks = [], []
    g_captures, gate_hooks = [], []
    if kind == "linear" and args.filler_write_penalty > 0:
        def _capture_write(_mod, _inp, out):
            w_captures.append(out)

        for b in model.blocks:
            write_hooks.append(b.attn.ww.register_forward_hook(_capture_write))
    if kind == "linear" and args.retention_penalty > 0:
        def _capture_gate(_mod, _inp, out):
            g_captures.append(out)

        for b in model.blocks:
            gate_hooks.append(b.attn.wg.register_forward_hook(_capture_gate))
    # Diagnostic: hard-suppress writes at every non-value token.  If the model
    # still learns, filler writes are not load-bearing and the ceiling is a
    # clean sum of facts.  Uses token ids remembered by the embedding hook.
    hard_hooks = []
    if kind == "linear" and args.hard_write_mask:
        hard_hooks = install_hard_write_mask(model, cfg["K"])

    n = sum(p.numel() for p in model.parameters())
    window = args.window or presets.get("window", 0)
    # fp32 accounting, conservative under AMP: S (H*dh*dh per layer) plus,
    # when the local-window hybrid is on, its carried K/V tail (2*W*d per
    # layer).  `prev` and the validity mask are O(d)/O(W) and omitted.
    win_elems = (2 * window * cfg["d"]) if (kind == "linear" and window) else 0
    state_kb = (cfg["layers"] * (cfg["h"] * (cfg["d"] // cfg["h"]) ** 2
                                  + win_elems) * 4 / 1024
                ) if kind == "linear" else None
    # Per-arm learning rate: a dense arm at d=448 diverges at the linear arm's
    # 1e-3 (it cannot even fit the curriculum's easy 2-fact start) but fits it
    # at 3e-4.  `--dense-lr` / the preset's `dense_lr` applies only to softmax
    # arms, so the shipped linear recipe stays at `--lr` if you want it.
    arm_lr = args.lr
    if kind == "softmax" and args.dense_lr > 0:
        arm_lr = args.dense_lr
    print(f"\n[{arm}] kind={kind} params={n:,} steps={steps} lr={arm_lr:g}"
          + (f" state={state_kb:.0f}KB" if state_kb else ""))

    if kind == "linear" and args.joint_selector:
        # A separate group lets the one-layer selector learn faster than the
        # model, and weight decay must not pull its zero-initialised weights
        # back toward zero.
        sel_ids = {id(model.wn.weight), id(model.wn.bias)}
        opt = torch.optim.AdamW([
            {"params": [p for p in model.parameters()
                        if id(p) not in sel_ids], "lr": arm_lr},
            {"params": [model.wn.weight, model.wn.bias],
             "lr": args.joint_selector_lr, "weight_decay": 0.0},
        ], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=arm_lr,
                                weight_decay=0.01)
    if args.lr_warmup_frac > 0:
        # Linear warmup then the same cosine shape as CosineAnnealingLR, so
        # the only change is the first few hundred steps.
        warm = max(1, int(args.lr_warmup_frac * steps))
        span = max(1, steps - warm)

        def _ratio(s):
            if s < warm:
                return (s + 1) / warm
            return 0.5 * (1.0 + math.cos(math.pi * (s - warm) / span))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _ratio)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    scaler = make_scaler(args.fp16 and device == "cuda")
    gen = torch.Generator(device=device).manual_seed(seed + 1000)
    # Joint training watches the shared selector on the same batches the model
    # sees, so `sel v/nv/acc` is a direct read of the gate the task loss is
    # shaping (and of whether it separated value tokens from the rest).
    sel_captures, sel_hook = [], None
    if kind == "linear" and args.joint_selector:
        sel_hook = model.wn.register_forward_hook(
            lambda _m, _i, out: sel_captures.append(out))
    joint_warm = (int(args.joint_selector_warmup * steps)
                  if kind == "linear" and args.joint_selector else 0)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    T_train = 2 * args.N + args.F_train + 2 * args.M - 1
    t0 = time.time()
    tokens = 0
    loss = None
    last_finite_loss = None
    skipped = 0
    for step in range(steps):
        if joint_warm and step == joint_warm:
            model.wn.requires_grad_(True)
            print(f"  joint selector unfrozen at step {step}")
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
        # Key-alphabet curriculum: a dense arm cannot form the induction
        # circuit when it must match among the full K keys from step 0 (it
        # collapses to the value marginal).  Starting with a small active key
        # set and growing it multiplicatively to K lets the circuit form and
        # then generalise.  Both arms share the schedule so the comparison is
        # fair; the linear arm is unaffected (it is given the write).
        kk_cur = None
        if args.k_curriculum:
            kfrac = min(1.0, step / max(1.0, args.k_ramp_frac * steps))
            kk_cur = max(
                args.k_floor,
                int(args.k_floor * (cfg["K"] / args.k_floor) ** kfrac))
        x, y, mask = make_train_batch(
            args.batch, n_cur, Ffill, m_cur,
            cfg["K"], cfg["FV"], gen, device, kk_cur)
        w_captures.clear()
        g_captures.clear()
        sel_captures.clear()
        with autocast_ctx(args.fp16 and device == "cuda"):
            # Only the query positions are scored.  Projecting the head at
            # every document position is pure waste, so select first.
            logits = model(x, head_mask=mask)
            ce_loss = F.cross_entropy(logits, y[mask])
        loss = ce_loss
        if w_captures and args.filler_write_penalty > 0:
            # Only value tokens should write: they are the tokens whose
            # previous token is the key.  Keys, filler and query keys write
            # junk into the same state.
            write_mask = ~((x >= cfg["K"]) & (x < 2 * cfg["K"]))
            if write_mask.any():
                # Squared hinge: once filler writes are below the target the
                # penalty is zero, so a large weight cannot starve fact writes.
                tgt = args.filler_write_target
                pen = sum(
                    torch.relu(
                        torch.sigmoid(w.float())[write_mask] - tgt
                    ).pow(2).mean()
                    for w in w_captures
                ) / len(w_captures)
                # Let the read circuit form before forcing selectivity.
                pw = min(1.0, step / max(
                    1.0, args.filler_write_warmup * steps))
                loss = loss + args.filler_write_penalty * pw * pen
        if g_captures and args.retention_penalty > 0:
            # Push the retention gate to 1: a clean sum of facts never decays,
            # so the answer stays readable however long the filler is.
            pen_g = sum(
                (1.0 - torch.sigmoid(g.float())).pow(2).mean()
                for g in g_captures
            ) / len(g_captures)
            pw_g = min(1.0, step / max(
                1.0, args.retention_warmup * steps))
            loss = loss + args.retention_penalty * pw_g * pen_g
        if sel_captures and args.selector_write_penalty > 0:
            # Self-supervised sparsity: penalise the mean write rate of the
            # token-role gate.  No value/non-value label is used; the task CE
            # decides *which* writes are worth their price, and the gate learns
            # to write rarely.  This is the label-free pressure that the
            # frozen stage-2 task-loss fit lacked.
            pen_s = torch.sigmoid(sel_captures[0].float()).mean()
            pw_s = min(1.0, step / max(
                1.0, args.selector_write_warmup * steps))
            loss = loss + args.selector_write_penalty * pw_s * pen_s
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            # Safety net.  The chunked kernel now keeps the intra-chunk math in
            # fp32 (see chunked_linear_attn._chunk_forward), so this should be
            # rare; before that fix it fired on ~76% of steps because a future
            # pair's fp16 q.k overflowed to inf and inf*0 became NaN.  Skip the
            # update and back the AMP scale off via the public state_dict API,
            # otherwise the scale never decays.
            skipped += 1
            if args.debug_nan and skipped == 1:
                trace_nonfinite(model, x, args.fp16 and device == "cuda")
            if scaler.is_enabled():
                state = scaler.state_dict()
                state["scale"] = max(1.0, float(state["scale"]) * 0.5)
                scaler.load_state_dict(state)
            sched.step()
            tokens += args.batch * x.shape[1]
            if skipped <= 5 or step % args.log_every == 0:
                print(f"  step {step:6d}/{steps}  loss nan (skip)  "
                      f"{time.time()-t0:.0f}s")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        last_finite_loss = loss.item()
        tokens += args.batch * x.shape[1]
        if step % args.log_every == 0 or step == steps - 1:
            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = (pred == y[mask]).float().mean().item()
            sel_log = ""
            if sel_captures:
                with torch.no_grad():
                    s = torch.sigmoid(sel_captures[0].float())
                    is_value = (x >= cfg["K"]) & (x < 2 * cfg["K"])
                    sel_acc = ((s > 0.5)
                               == is_value.unsqueeze(-1)).float().mean()
                    sel_log = (f"  sel v {float(s[is_value].mean()):.3f}"
                               f" nv {float(s[~is_value].mean()):.2e}"
                               f" acc {float(sel_acc):.3f}")
            print(f"  step {step:6d}/{steps}  loss {ce_loss.item():.3f}  "
                  f"batch_acc {acc:.2f}{sel_log}  {time.time()-t0:.0f}s")

    for h in write_hooks + gate_hooks + hard_hooks:
        h.remove()
    if sel_hook is not None:
        sel_hook.remove()

    # Stage 2: with the read frozen, teach the write gate to ignore non-value
    # tokens and (optionally) pin retention to 1.  Cheap, and it is what makes
    # the state a clean sum of facts at any document length.
    if kind == "linear" and args.no_forget:
        with torch.no_grad():
            for b in model.blocks:
                b.attn.wg.weight.zero_()
                b.attn.wg.bias.fill_(20.0)
    calibration = None
    if kind == "linear" and args.joint_selector:
        # Joint training already fit the gate with the model; a second frozen
        # stage would only undo that co-adaptation.  Deploy the learned gate
        # either soft or as a hard 0/1 mask (a soft tail accumulates over 1M
        # tokens when the retention gate is pinned).
        model.hard_selector = bool(args.deploy_hard_selector
                                   or args.straight_through_selector)
        calibration = {"kind": "joint", "steps": steps,
                       "selector_lr": args.joint_selector_lr,
                       "warmup_frac": args.joint_selector_warmup,
                       "write_penalty": args.selector_write_penalty,
                       "ste": bool(getattr(args, "straight_through_selector",
                                           False)),
                       "shared": bool(args.selector_shared),
                       "hard": model.hard_selector}
    elif kind == "linear" and args.gate_calib_steps > 0:
        if args.gate_calib_objective == "task":
            calibrate_selector_task_loss(
                model, cfg, args, args.gate_calib_steps,
                args.gate_calib_filler, args.gate_calib_lr, device)
        else:
            calibrate_write_gates(
                model, cfg, args, args.gate_calib_steps,
                args.gate_calib_filler, args.gate_calib_lr, device)
        # Deploy the learned selector as a hard 0/1 mask: with no decay, even
        # a small tail of non-value writes accumulates over 100K tokens.
        model.hard_selector = True
        calibration = {"kind": "selector", "steps": args.gate_calib_steps,
                       "filler": args.gate_calib_filler,
                       "objective": args.gate_calib_objective,
                       "no_forget": args.no_forget}
    if kind == "linear" and args.selector_threshold_sweep \
            and model.hard_selector:
        sweep = calibrate_selector_threshold(model, cfg, args, device)
        if calibration is None:
            calibration = {"kind": "threshold"}
        calibration["threshold_sweep"] = sweep

    train_peak = peak_mb(device)
    train_s = time.time() - t0
    print(f"  {tokens/max(1e-9, train_s):,.0f} tok/s  "
          f"peak {train_peak:.0f} MB  {train_s:.0f}s"
          + (f"  skipped {skipped} non-finite step(s)" if skipped else ""))

    save_path = ""
    if args.save:
        save_path = f"{args.save}_{arm}_s{seed}.pt"
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(), "cfg": cfg,
                    "args": vars(args), "calibration": calibration},
                   save_path)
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
        "lr": arm_lr,
        "ingest_chunk": args.ingest_chunk,
        "train_loss": (last_finite_loss if last_finite_loss is not None
                       else float("nan")),
        "skipped_steps": skipped, "train_s": train_s,
        "train_peak_mb": train_peak,
        "train_tok_s": tokens / max(1e-9, train_s),
        "train_eval": train_eval,
        "evals": evals,
        "save_path": save_path,
        "retention": retention,
        "calibration": calibration,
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
    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    multi = any(len(rs) > 1 for rs in by_arm.values())
    lines = []
    lines.append("| arm | params | state | " + " | ".join(
        f"{L:,} tok" for L in lens) + " |")
    lines.append("|---|---|---|" + "---|" * len(lens))
    if multi:
        # Aggregate over seeds: mean ± std per length.
        for arm, rs in by_arm.items():
            r0 = rs[0]
            state = f"{r0['state_kb']:.0f} KB" if r0["state_kb"] else "O(T)"
            cols = []
            for L in lens:
                vals = [e["acc"] for r in rs for e in r["evals"]
                        if e["L"] == L and e["status"] == "ok"]
                if vals:
                    m = sum(vals) / len(vals)
                    s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
                    cols.append(f"{m:.2f} ± {s:.2f}" if len(vals) > 1
                                else f"{m:.2f}")
                else:
                    cols.append("-")
            lines.append(f"| {arm} | {r0['params']:,} | {state} | "
                         + " | ".join(cols) + " |")
        n = max(len(rs) for rs in by_arm.values())
        lines.append("")
        lines.append(f"_mean ± std over {n} seeds._")
    else:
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
                 "lr": rs[0].get("lr"), "seeds": len(rs), "acc": {}}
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
    ap.add_argument("--batch", type=int, default=0,
                    help="training batch. Under --equal-flops a larger batch "
                         "halves the step count so total tokens (and FLOPs) "
                         "stay fixed; use it to raise GPU utilisation, not to "
                         "buy more compute")
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--dense-lr", type=float, default=0.0,
                    help="learning rate for the softmax arms only (0 = the "
                         "preset's dense_lr, else --lr).  A wide dense arm "
                         "diverges at the linear arm's 1e-3; the T4 preset "
                         "uses 3e-4.")
    ap.add_argument("--lr-warmup-frac", type=float, default=0.0,
                    help="fraction of steps spent linearly warming up the "
                         "learning rate, then cosine decay; 0 keeps the "
                         "shipped recipe (cosine from step 0)")
    ap.add_argument("--window", type=int, default=0,
                    help="linear arm only: add exact causal softmax attention "
                         "over the last W tokens to the state read (0=off); "
                         "hybrid local-exact + global-state, zero new params")
    ap.add_argument("--chunk", type=int, default=0,
                    help="chunk size for the exact chunked kernel (0 = preset)")
    ap.add_argument("--stream-chunk", type=int, default=0)
    ap.add_argument("--ingest-chunk", type=int, default=128,
                    help="state-only ingest chunk; the last block has no C x C "
                         "term, the others trade intra work for fewer launches")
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
    ap.add_argument("--k-curriculum", dest="k_curriculum",
                    action="store_true", default=False,
                    help="grow the ACTIVE key alphabet from --k-floor to K "
                         "over the first --k-ramp-frac of steps. A dense arm "
                         "collapses to the value marginal when it must match "
                         "among all K keys from step 0; growing the key "
                         "alphabet lets the induction circuit form. Both arms "
                         "share the schedule.")
    ap.add_argument("--k-floor", type=int, default=8,
                    help="starting active key alphabet for --k-curriculum")
    ap.add_argument("--k-ramp-frac", type=float, default=2.0 / 3.0,
                    help="fraction of steps spent growing the key alphabet to K")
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
    ap.add_argument("--filler-write-penalty", type=float, default=0.0,
                    help="weight of an auxiliary loss that pushes the write "
                         "gate to zero on every non-value token (keys, filler "
                         "and query keys).  Directly teaches the selectivity "
                         "that short-filler training never has to learn; "
                         "0 disables it.")
    ap.add_argument("--filler-write-target", type=float, default=0.02,
                    help="non-value write gate level below which the "
                         "selectivity penalty stops pushing (squared hinge)")
    ap.add_argument("--filler-write-warmup", type=float, default=0.3,
                    help="fraction of steps before the selectivity penalty "
                         "ramps to full strength")
    ap.add_argument("--retention-penalty", type=float, default=0.0,
                    help="weight of an auxiliary loss that pushes the "
                         "retention gate to 1, so facts written early survive "
                         "arbitrarily long filler; 0 disables it.")
    ap.add_argument("--retention-warmup", type=float, default=0.3,
                    help="fraction of steps before the retention penalty "
                         "ramps to full strength")
    ap.add_argument("--hard-write-mask", action="store_true",
                    help="diagnostic: force the write gate to zero at every "
                         "non-value token during train and eval.  Tests "
                         "whether filler writes are load-bearing.")
    ap.add_argument("--gate-calib-steps", type=int, default=0,
                    help="stage-2 steps that fit only the token-role write "
                         "selector after the main training loop; 0 = off")
    ap.add_argument("--gate-calib-filler", type=int, default=0,
                    help="max filler length used by stage-2 calibration; "
                         "0 = 128 for bce, 8x F_train for task")
    ap.add_argument("--gate-calib-lr", type=float, default=1e-1,
                    help="learning rate for the stage-2 selector fit")
    ap.add_argument("--gate-calib-objective", choices=["bce", "task"],
                    default="bce",
                    help="bce: supervised value/non-value fit (original); "
                         "task: learn the selector from the recall CE only")
    ap.add_argument("--joint-selector", action="store_true",
                    help="train the token-role selector jointly with the model "
                         "on the recall loss instead of a frozen stage-2 fit. "
                         "Use a long --f-train so the gate sees why stray "
                         "writes hurt; it is the only path that lets the "
                         "selector and the read circuit co-adapt.")
    ap.add_argument("--joint-selector-lr", type=float, default=1e-2,
                    help="learning rate for the jointly trained selector")
    ap.add_argument("--joint-selector-warmup", type=float, default=0.25,
                    help="fraction of steps the selector is held at ~1 so the "
                         "read circuit forms before the gate starts moving")
    ap.add_argument("--joint-selector-bias", type=float, default=4.0,
                    help="initial selector bias for joint training.  The "
                         "stage-2 init of 10 has a derivative of 4.5e-5 and "
                         "cannot learn in a joint run; 4 (sel ~0.98) keeps the "
                         "gate near-open with a usable gradient.")
    ap.add_argument("--selector-write-penalty", type=float, default=0.0,
                    help="weight of a label-free penalty on the mean write "
                         "rate of the token-role gate during joint training. "
                         "The task CE decides which writes are worth it.")
    ap.add_argument("--selector-write-warmup", type=float, default=0.25,
                    help="fraction of steps before the write-rate penalty "
                         "ramps to full strength")
    ap.add_argument("--deploy-hard-selector", action="store_true",
                    help="deploy the jointly trained selector as a hard 0/1 "
                         "mask; recommended when --no-forget is set, because a "
                         "soft non-value tail accumulates over 1M tokens")
    ap.add_argument("--straight-through-selector", action="store_true",
                    help="joint selector only: use the deployed hard 0/1 mask "
                         "in the forward pass during training with a "
                         "straight-through gradient to the selector logits, so "
                         "train and deploy gates match exactly")
    ap.add_argument("--selector-shared", action="store_true",
                    help="emit one token-role logit shared across all heads "
                         "instead of one logit per head (the token role is a "
                         "scalar; the per-head selector let the joint loss "
                         "write a fact on only a subset of heads)")
    ap.add_argument("--selector-threshold-sweep", action="store_true",
                    help="choose the hard selector threshold by held-out "
                         "long-filler exact-match recall instead of 0.5.  "
                         "Label-free: no value/non-value role labels.")
    ap.add_argument("--selector-threshold-batches", type=int, default=4,
                    help="held-out batches per threshold in the sweep")
    ap.add_argument("--selector-threshold-filler", type=int, default=0,
                    help="filler length for the threshold sweep; 0 = "
                         "max(8192, 32 x F_train)")
    ap.add_argument("--no-forget", action="store_true",
                    help="pin the retention gate to 1 after training, so "
                         "facts written early never decay")
    ap.add_argument("--equal-flops", dest="equal_flops", action="store_true",
                    default=True)
    ap.add_argument("--no-equal-flops", dest="equal_flops",
                    action="store_false")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--debug-nan", action="store_true",
                    help="on the first non-finite loss, replay the batch with "
                         "hooks and print the first module that produced a "
                         "non-finite output (fp16 overflow diagnosis)")
    ap.add_argument("--out", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--save", default="",
                    help="prefix for saved model checkpoints")
    args = ap.parse_args()

    if args.straight_through_selector and not args.joint_selector:
        ap.error("--straight-through-selector is a joint-selector option; "
                 "add --joint-selector")
    preset = PRESETS[args.preset]
    args.K = args.k or preset["K"]
    args.FV = args.fv or preset["FV"]
    if args.K > 96:
        print(f"WARNING: K={args.K} makes the target a {args.K}-way copy. "
              f"This recipe collapses to the uniform value marginal above "
              f"K~96; use --k 64 for a run that trains.")
    args.N = args.n_facts or preset["N"]
    args.F_train = args.f_train or preset["F_train"]
    if not args.gate_calib_filler:
        # The task-loss selector needs filler long enough for stray writes to
        # actually hurt; the supervised BCE fit does not.
        args.gate_calib_filler = (
            8 * args.F_train if args.gate_calib_objective == "task" else 128)
    args.M = args.m_queries or preset["M"]
    args.steps = args.steps or preset["steps"]
    args.batch = args.batch or preset["batch"]
    args.lr = args.lr or preset["lr"]
    args.dense_lr = args.dense_lr or preset.get("dense_lr", 0.0)
    args.lr_warmup_frac = (args.lr_warmup_frac
                           if args.lr_warmup_frac > 0
                           else preset.get("lr_warmup_frac", 0.0))
    args.chunk = args.chunk or preset.get("chunk", 64)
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
          f"batch={args.batch} chunk={args.chunk} lens={args.lens}")
    print(f"lr={args.lr:g} dense_lr={args.dense_lr or args.lr:g} "
          f"lr_warmup_frac={args.lr_warmup_frac:g}")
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
