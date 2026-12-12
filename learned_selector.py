"""Can the model learn what to write? The supervised selector, removed.

The shipped long-context result uses a token-role selector: a small supervised
mask decides which tokens enter the fast-weight state. That is the most
awkward caveat in the whole story, because it means a human (or a labelled
auxiliary task) chose the writes.

This experiment deletes that supervisor. The same delta-rule state is trained
four ways on streaming associative recall:

  learned  b_t = sigmoid(gate)              -- the write gate is a parameter
  oracle   b_t = 1 at value tokens, else 0  -- the supervisor, as an upper bound
  all      b_t = 1 everywhere               -- no selectivity at all
  none     b_t = 0 everywhere               -- no memory; the floor

The learned gate can read the token content (`--gate-kind content`), the token
id (`token`), or both. The headline uses `token`: it is the same kind of
per-token gate the model already has as `ww(E(x))`.

Everything else is identical: same data, same width, same steps, same loss.
Retention is pinned to 1 so the only thing that varies is *which tokens are
written*. If `learned` matches `oracle`, the selector was a scaffold and the
model can discover the write policy itself.

The task is the one from `palimpsest_torch.py`: a stream of key/value pairs,
then a query key, predict its value. The state stores v at the key of the
*previous* token, so a value is filed under the key that precedes it.

Run:  python learned_selector.py
      python learned_selector.py --steps 800 --N 32 --seeds 3 --gate-kind token
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from chunked_delta_torch import chunk_delta

MODES = ("learned", "oracle", "all", "none")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def make_recall_batch(gen, B, N, K, device):
    """Return (x, y) with x length 2N+1. Positions: key, value, ..., query key."""
    keys = torch.argsort(torch.rand(B, K, generator=gen, device=device), dim=1)[
        :, :N
    ] + 1
    vals = torch.randint(K + 1, 2 * K + 1, (B, N), generator=gen, device=device)
    qidx = torch.randint(0, N, (B,), generator=gen, device=device)
    full = torch.empty(B, 2 * N + 2, dtype=torch.long, device=device)
    full[:, 0 : 2 * N : 2] = keys
    full[:, 1 : 2 * N : 2] = vals
    full[:, 2 * N] = keys[torch.arange(B, device=device), qidx]
    full[:, 2 * N + 1] = vals[torch.arange(B, device=device), qidx]
    return full[:, :-1], full[:, 1:]


def value_mask(T, device):
    """1 at odd positions (the value of each pair), 0 elsewhere."""
    pos = torch.arange(T, device=device)
    return (pos % 2 == 1).float()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


class GatedRecall(nn.Module):
    """One delta-rule state, one learned write gate, one read head.

    Keys and values are *fixed*: a frozen random unit codebook maps every
    token id to a key vector, and the written value is the token's one-hot
    identity. There is no learned value projection to quietly zero out
    irrelevant writes, so the gate is the only thing that can keep the state
    clean. That is the point: the write policy has to carry the load.
    """

    def __init__(
        self,
        vocab,
        d,
        mode="learned",
        chunk=16,
        gate_hidden=32,
        gate_kind="content",
    ):
        super().__init__()
        self.mode = mode
        self.chunk = chunk
        self.vocab = vocab
        self.gate_kind = gate_kind
        cb = torch.randn(vocab, d)
        cb = F.normalize(cb, dim=-1)
        self.register_buffer("codebook", cb)
        self.Wq = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.Wq.weight)
        self.content_gate = None
        self.token_gate = None
        if gate_kind in ("content", "both"):
            if gate_hidden:
                self.content_gate = nn.Sequential(
                    nn.Linear(d, gate_hidden),
                    nn.GELU(),
                    nn.Linear(gate_hidden, 1),
                )
            else:
                self.content_gate = nn.Linear(d, 1)
            last = self.content_gate[-1] if gate_hidden else self.content_gate
            nn.init.constant_(last.bias, 0.0)
        if gate_kind in ("token", "both"):
            self.token_gate = nn.Embedding(vocab, 1)
            nn.init.zeros_(self.token_gate.weight)

    def gate_logits(self, e, x):
        logit = torch.zeros(e.shape[:2], device=e.device, dtype=e.dtype)
        if self.content_gate is not None:
            logit = logit + self.content_gate(e).squeeze(-1)
        if self.token_gate is not None:
            logit = logit + self.token_gate(x).squeeze(-1)
        return logit

    def write_gate(self, e, x):
        if self.mode == "learned":
            return torch.sigmoid(self.gate_logits(e, x))
        if self.mode == "oracle":
            return value_mask(e.shape[1], e.device).expand(e.shape[0], -1)
        if self.mode == "all":
            return torch.ones(e.shape[:2], device=e.device, dtype=e.dtype)
        return torch.zeros(e.shape[:2], device=e.device, dtype=e.dtype)

    def forward(self, x, return_gate=False):
        B, T = x.shape
        e = self.codebook[x]                     # (B,T,d) fixed keys
        q = self.Wq(e)                           # learned read direction
        b = self.write_gate(e, x)
        # File a token's identity under the key of the token before it.
        idx = torch.zeros_like(x)
        idx[:, 1:] = x[:, :-1]
        ks = self.codebook[idx]                  # (B,T,d)
        v = F.one_hot(x, self.vocab).to(e.dtype)  # (B,T,V) forced value
        a = torch.ones(B, T, device=x.device, dtype=e.dtype)
        out, S = chunk_delta(q, ks, v, a, b, C=self.chunk)
        if return_gate:
            return out, b, S
        return out


# ---------------------------------------------------------------------------
# train / eval
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model, N, K, B=512, device="cpu"):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)
    correct = total = 0
    for _ in range(4):
        x, y = make_recall_batch(gen, max(1, B // 4), N, K, device)
        pred = model(x)[:, -1].argmax(-1)
        correct += int((pred == y[:, -1]).sum())
        total += int(y.shape[0])
    model.train()
    return correct / max(1, total)


@torch.no_grad()
def gate_report(model, N, K, device="cpu", B=256):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(7)
    x, _ = make_recall_batch(gen, B, N, K, device)
    _, b, _ = model(x, return_gate=True)
    pos = torch.arange(x.shape[1], device=device)
    key_pos = pos % 2 == 0
    key_pos[-1] = False  # query key, separate
    val_pos = pos % 2 == 1
    q_pos = pos == x.shape[1] - 1
    return {
        "key": float(b[:, key_pos].mean()),
        "val": float(b[:, val_pos].mean()),
        "query": float(b[:, q_pos].mean()),
        "val_frac_on": float((b[:, val_pos] > 0.5).float().mean()),
        "key_frac_on": float((b[:, key_pos] > 0.5).float().mean()),
    }


def train(
    mode,
    steps,
    N,
    K,
    d,
    batch,
    lr,
    device,
    seed=0,
    log_every=0,
    gate_l1=0.0,
    gate_kind="content",
):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = GatedRecall(
        vocab=2 * K + 1, d=d, mode=mode, chunk=16, gate_kind=gate_kind
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.time()
    hist = []
    for step in range(steps):
        x, y = make_recall_batch(g, batch, N, K, device)
        logits, b, _ = model(x, return_gate=True)
        loss = F.cross_entropy(logits[:, -1], y[:, -1])
        if gate_l1:
            loss = loss + gate_l1 * b.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            acc = evaluate(model, N, K, B=256, device=device)
            hist.append((step, float(loss.item()), acc))
            print(
                f"  step {step:5d}  loss {loss.item():.3f}  "
                f"acc@{N} {acc:.2f}  {time.time() - t0:.0f}s"
            )
    return model, hist


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--N", type=int, default=16, help="facts per training document")
    ap.add_argument("--K", type=int, default=64, help="key alphabet size")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="number of training seeds")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--gate-l1", type=float, default=0.0,
                    help="L1 pressure on the write gate (pushes it sparse)")
    ap.add_argument("--gate-kind", default="token",
                    choices=("content", "token", "both"),
                    help="what the learned gate reads: token content, token id, or both")
    ap.add_argument("--ckpt-dir", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"device={device}  d={args.d}  N_train={args.N}  K={args.K}  "
        f"steps={args.steps}  batch={args.batch}"
    )
    print(
        "task: key value key value ... query_key -> predict value  "
        "(state stores v under the previous key)"
    )

    eval_Ns = [n for n in (8, 16, 32, 48) if n <= args.K]
    configs = []
    for mode in args.modes:
        if mode == "learned":
            configs.append((f"learned-{args.gate_kind}", "learned", args.gate_kind))
        else:
            configs.append((mode, mode, "content"))

    results = {}
    for label, mode, kind in configs:
        print(f"\n[{label}]  ({args.seeds} seed{'s' if args.seeds > 1 else ''})")
        acc_runs = {n: [] for n in eval_Ns}
        gate_runs = []
        for s in range(args.seeds):
            model, _ = train(
                mode,
                args.steps,
                args.N,
                args.K,
                args.d,
                args.batch,
                args.lr,
                device,
                seed=args.seed + s,
                log_every=args.log_every,
                gate_l1=args.gate_l1,
                gate_kind=kind,
            )
            for n in eval_Ns:
                acc_runs[n].append(
                    evaluate(model, n, args.K, B=512, device=device)
                )
            gate_runs.append(gate_report(model, args.N, args.K, device=device))
            if args.ckpt_dir:
                import os

                os.makedirs(args.ckpt_dir, exist_ok=True)
                path = os.path.join(args.ckpt_dir, f"gate-{label}-s{s}.pt")
                torch.save(model.state_dict(), path)

        def stat(xs):
            m = sum(xs) / len(xs)
            v = sum((x - m) ** 2 for x in xs) / len(xs)
            return m, v**0.5

        means = {n: stat(acc_runs[n])[0] for n in eval_Ns}
        stds = {n: stat(acc_runs[n])[1] for n in eval_Ns}
        gate = {
            k: sum(g[k] for g in gate_runs) / len(gate_runs) for k in gate_runs[0]
        }
        results[label] = (means, stds, gate)
        line = "  ".join(
            f"N={n:<2d} {means[n]:.2f}±{stds[n]:.2f}" for n in eval_Ns
        )
        print(f"  accuracy: {line}")
        print(
            f"  gate b at N={args.N}: key {gate['key']:.2f}  "
            f"val {gate['val']:.2f}  query {gate['query']:.2f}  "
            f"| val>0.5 {gate['val_frac_on']:.2f}  key>0.5 {gate['key_frac_on']:.2f}"
        )

    print("\n  summary (exact match, mean of seeds)")
    print("  arm                " + "  ".join(f"N={n:<2d}" for n in eval_Ns))
    for label, _, _ in configs:
        means, stds, _ = results[label]
        cells = "  ".join(f"{means[n]:.2f}±{stds[n]:.2f}" for n in eval_Ns)
        print(f"  {label:<18} {cells}")
    print(
        "\n  If learned ~= oracle and both beat all, the write policy was never"
        "\n  the crutch: it is learnable from the task loss alone."
    )


if __name__ == "__main__":
    main()
