"""Palimpsest + recurrence: memory that thinks.

Memory alone recalls a fact; it cannot follow a chain.  This model streams a
graph into a fixed fast-weight state, then iterates the state R times:

    z <- S z      (R times, no new parameters)

Each loop follows one edge.  So reasoning depth is bought with COMPUTE at
inference, not with parameters -- the pillar-break the whole project is about.
A dense transformer's hop count is fixed by its layer count at train time; this
model's hop count is a runtime knob.

Task: chain following.  Stream a random permutation pi as edges (i, pi(i)),
then query start and predict pi^L(start).

The interesting question is NOT "can it do 4 hops after training on 4 hops".
It is: can it learn ONE operator -- "advance one edge" -- and then compose it
to ANY depth, including depths it never saw?  To force that, we supervise the
state at EVERY depth 0..L_max with the matching target pi^r(start).  The model
must then find a single consistent representation z_r = e_{pi^r(start)} and a
single operator S = pi, which composes for free.

Run:  python chain.py
"""

import time

import numpy as np

from model import Adam

DT = np.float32


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class ChainConfig:
    def __init__(self, vocab, d, ds, seq_len):
        self.vocab, self.d, self.ds, self.seq_len = vocab, d, ds, seq_len


class ChainModel:
    def __init__(self, cfg, loops, rng):
        self.cfg, self.loops = cfg, loops
        d, ds, V = cfg.d, cfg.ds, cfg.vocab
        s = 1.0 / np.sqrt(d)

        def w(*shape):
            return rng.normal(0.0, s, size=shape).astype(DT)

        self.p = {
            "E": w(V, d),
            "P": w(2, d),           # parity embedding: key vs value position
            "W": w(d, ds),          # tied key/value/query projection
            "Wout": w(ds, V),
            "wg": w(d),
            "ww": w(d),
            "bg": np.array(6.0, DT),   # near-perfect retention (g ~ 0.998)
            "bw": np.array(0.0, DT),
        }

    @property
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # ---------------------------------------------------------------- forward
    def forward(self, x, target=None):
        """target: None | (B,) single depth-R target | (B, R+1) all depths.

        Returns (logits_all, cache) where logits_all has shape (B, R+1, V):
        logits_all[:, r] is the prediction after r loops (r = 0..R).
        """
        p, cfg, R = self.p, self.cfg, self.loops
        d, ds = cfg.d, cfg.ds
        B, T = x.shape

        e = p["E"][x] + p["P"][np.arange(T) % 2][None, :, :]
        k = e @ p["W"]
        v = k
        q = k
        g = sigmoid(e @ p["wg"] + p["bg"])
        w = sigmoid(e @ p["ww"] + p["bw"])

        S = np.zeros((B, ds, ds), DT)
        prev = np.zeros((B, ds), DT)
        Ss = np.empty((B, T, ds, ds), DT)
        prevs = np.empty((B, T, ds), DT)
        for t in range(T):
            prevs[:, t] = prev
            S = g[:, t, None, None] * S + w[:, t, None, None] * (
                v[:, t, :, None] * prev[:, None, :])
            Ss[:, t] = S
            prev = k[:, t]

        # state holds the edges (before the QUERY token at T-2); start is at T-1
        Sq = Ss[:, T - 3]
        z = q[:, T - 1]
        zs = [z]
        for _ in range(R):
            z = np.einsum("bij,bj->bi", Sq, z)
            zs.append(z)
        logits_all = np.stack([zz @ p["Wout"] for zz in zs], axis=1)  # B,R+1,V

        cache = dict(x=x, e=e, k=k, v=v, q=q, g=g, w=w, Ss=Ss, prevs=prevs,
                     Sq=Sq, zs=zs, B=B, T=T, R=R)
        if target is None:
            return logits_all, cache

        V = cfg.vocab
        idx = np.arange(B)
        dlogits_all = np.zeros_like(logits_all)

        def ce(depth, tgt):
            lg = logits_all[:, depth]
            mx = lg.max(axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            pr = ex / ex.sum(axis=1, keepdims=True)
            l = float(-np.log(pr[idx, tgt] + DT(1e-9)).mean())
            d = pr.copy()
            d[idx, tgt] -= 1.0
            d /= B
            return l, d

        target = np.asarray(target)
        if target.ndim == 1:                 # single depth R
            loss, dlogits_all[:, R] = ce(R, target)
        else:                                # all depths 0..R
            loss = 0.0
            for r in range(R + 1):
                l, d = ce(r, target[:, r])
                loss += l
                dlogits_all[:, r] = d
            loss /= (R + 1)
            dlogits_all /= (R + 1)

        cache["dlogits_all"] = dlogits_all
        return loss, cache

    # --------------------------------------------------------------- backward
    def backward(self, cache):
        p, cfg, R = self.p, self.cfg, self.loops
        d, ds = cfg.d, cfg.ds
        B, T = cache["B"], cache["T"]
        e, v, q = cache["e"], cache["v"], cache["q"]
        g, w = cache["g"], cache["w"]
        Ss, prevs = cache["Ss"], cache["prevs"]
        Sq, zs = cache["Sq"], cache["zs"]
        dlogits_all = cache["dlogits_all"]

        gd = {}
        gd["Wout"] = sum(zs[r].T @ dlogits_all[:, r] for r in range(R + 1))
        dz = [dlogits_all[:, r] @ p["Wout"].T for r in range(R + 1)]

        dSq = np.zeros((B, ds, ds), DT)
        for r in range(R, 0, -1):
            dSq += np.einsum("bi,bj->bij", dz[r], zs[r - 1])
            dz[r - 1] += np.einsum("bij,bi->bj", Sq, dz[r])

        dq0 = dz[0]
        dSs = np.zeros((B, T, ds, ds), DT)
        dSs[:, T - 3] += dSq
        dq_g = np.zeros((B, T, ds), DT)
        dq_g[:, T - 1] += dq0

        # scan backward
        dS = np.zeros((B, ds, ds), DT)
        dk_g = np.zeros((B, T, ds), DT)
        dv_g = np.zeros((B, T, ds), DT)
        dg_g = np.zeros((B, T), DT)
        dw_g = np.zeros((B, T), DT)
        dprev_used = np.zeros((B, T, ds), DT)

        for t in reversed(range(T)):
            dS = dS + dSs[:, t]
            Sprev = Ss[:, t - 1] if t > 0 else np.zeros((B, ds, ds), DT)
            dg_g[:, t] = (dS * Sprev).sum(axis=(1, 2))
            outer = v[:, t, :, None] * prevs[:, t][:, None, :]
            dw_g[:, t] = (dS * outer).sum(axis=(1, 2))
            dv_g[:, t] = w[:, t, None] * np.einsum("bdk,bk->bd", dS, prevs[:, t])
            dprev_used[:, t] = w[:, t, None] * np.einsum("bdk,bd->bk", dS, v[:, t])
            dS = g[:, t, None, None] * dS

        for t in range(1, T):
            dk_g[:, t - 1] += dprev_used[:, t]

        er = e.reshape(-1, d)
        dpre_g = dg_g * g * (1 - g)
        dpre_w = dw_g * w * (1 - w)
        gd["W"] = er.T @ (dk_g + dv_g + dq_g).reshape(-1, ds)
        gd["wg"] = er.T @ dpre_g.reshape(-1)
        gd["ww"] = er.T @ dpre_w.reshape(-1)
        gd["bg"] = np.array(dpre_g.sum(), DT)
        gd["bw"] = np.array(dpre_w.sum(), DT)

        de = ((dk_g + dv_g + dq_g) @ p["W"].T
              + dpre_g[:, :, None] * p["wg"] + dpre_w[:, :, None] * p["ww"])
        dE = np.zeros_like(p["E"])
        np.add.at(dE, cache["x"], de)
        gd["E"] = dE
        dP = np.zeros_like(p["P"])
        dP[0] = de[:, 0::2, :].sum(axis=(0, 1))
        dP[1] = de[:, 1::2, :].sum(axis=(0, 1))
        gd["P"] = dP
        return gd


# ---------------------------------------------------------------------------
def make_chain_batch(rng, B, V, L_max):
    """Return x and targets[:, r] = pi^r(start) for r = 0..L_max."""
    perm = np.argsort(rng.random((B, V)), axis=1)
    start = rng.integers(0, V, size=B)
    ar = np.arange(B)
    targets = np.empty((B, L_max + 1), dtype=np.int64)
    cur = start.copy()
    targets[:, 0] = cur
    for r in range(1, L_max + 1):
        cur = perm[ar, cur]
        targets[:, r] = cur

    T = 2 * V + 2
    x = np.empty((B, T), dtype=np.int64)
    for i in range(V):
        x[:, 2 * i] = i
        x[:, 2 * i + 1] = perm[:, i]
    x[:, 2 * V] = V          # QUERY marker
    x[:, 2 * V + 1] = start
    return x, targets


def accuracy_all(model, rng, V, depths, B=512):
    """One forward pass with R = max(depths); accuracy at each requested depth."""
    L_max = max(depths)
    x, targets = make_chain_batch(rng, B, V, L_max)
    saved = model.loops
    model.loops = L_max
    logits_all, _ = model.forward(x)
    model.loops = saved
    pred = logits_all.argmax(axis=-1)                 # B, L_max+1
    return {L: float((pred[:, L] == targets[:, L]).mean()) for L in depths}


def train(V=8, L_max=4, steps=3000, d=32, ds=32, batch=64, lr=5e-3,
          seed=0, single_depth=None, verbose=True):
    """If single_depth is set, supervise ONLY that depth (the old behaviour)."""
    rng = np.random.default_rng(seed)
    cfg = ChainConfig(vocab=V + 1, d=d, ds=ds, seq_len=2 * V + 2)
    m = ChainModel(cfg, L_max, rng)
    opt = Adam(m, lr=lr)
    run = None
    for step in range(steps):
        x, targets = make_chain_batch(rng, batch, V, L_max)
        if single_depth is not None:
            # R must equal the supervised depth, or the 1-D target is applied
            # at the wrong loop (this was the single@1 bug).
            saved = m.loops
            m.loops = single_depth
            loss, cache = m.forward(x, targets[:, single_depth])
            grads = m.backward(cache)
            m.loops = saved
            opt.step(grads, clip=1.0)
        else:
            loss, cache = m.forward(x, targets)
            opt.step(m.backward(cache), clip=1.0)
        run = loss if run is None else 0.98 * run + 0.02 * loss
        if verbose and (step % 500 == 0 or step == steps - 1):
            ev = accuracy_all(m, rng, V, [1, 2, 3, 4, 5, 6, 7, 8])
            accs = "  ".join(f"L{k}:{v:.2f}" for k, v in ev.items())
            print(f"    step {step:5d}  loss {run:.3f}  {accs}")
    return m, cfg


def show(m, rng, V, depths):
    ev = accuracy_all(m, rng, V, depths)
    print(f"    {'L':>3} {'acc':>6}")
    for L in depths:
        tag = ""
        print(f"    {L:>3} {ev[L]:>6.2f}{tag}")
    return ev


if __name__ == "__main__":
    V, ds = 8, 32
    depths = [1, 2, 3, 4, 5, 6, 7, 8]
    print(f"chain following: V={V} nodes, answer = pi^L(start)\n")

    print("[1] MULTI-DEPTH training: supervise every depth 0..4.")
    print("    The model must learn ONE operator and compose it.\n")
    t = time.time()
    m, cfg = train(V=V, L_max=4, steps=3000, d=32, ds=ds, lr=5e-3)
    print(f"    ({m.n_params:,} params, state {cfg.ds*cfg.ds*4/1024:.0f} KB, "
          f"{time.time()-t:.0f}s)\n")
    print("    accuracy vs TRUE chain length L (trained on 1..4, tested to 8):")
    rng = np.random.default_rng(7)
    ev_multi = show(m, rng, V, depths)
    trained = [L for L in depths if L <= 4]
    unseen = [L for L in depths if L > 4]
    print(f"\n    trained depths {trained}: mean acc "
          f"{np.mean([ev_multi[L] for L in trained]):.2f}")
    print(f"    UNSEEN depths {unseen}: mean acc "
          f"{np.mean([ev_multi[L] for L in unseen]):.2f}\n")

    print("[2] EXTREME control: supervise ONLY depth 1 -- one hop, ever.")
    print("    Can a single learned edge compose ten times?\n")
    m1, _ = train(V=V, L_max=4, steps=2000, d=32, ds=ds, lr=5e-3,
                  single_depth=1)
    print()
    depths1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    print("    accuracy vs TRUE chain length L (trained on L=1 only):")
    rng = np.random.default_rng(7)
    ev_single = show(m1, rng, V, depths1)
    print(f"\n    one hop only: acc@1 {ev_single[1]:.2f}, "
          f"acc@2 {ev_single[2]:.2f}, acc@5 {ev_single[5]:.2f}, "
          f"acc@10 {ev_single[10]:.2f}")
    print("\n    One edge is enough to induce an operator; the loop composes it.")
