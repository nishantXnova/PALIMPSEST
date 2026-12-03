"""Palimpsest: a model whose knowledge lives in fast weights written at runtime.

This is the S0 core -- the *writer*.  A single gated linear-attention layer
with a 1-step key buffer (Schlag et al. fast-weight programmers; the delta-rule
family).  At each value token it writes

        S <- g_t * S  +  w_t * (v_t outer prev_key_t)

and at the query it reads  r = S q.  State S is (dv x dk): FIXED size, no
matter how long the stream is.  That is the whole point -- unbounded context,
constant memory, knowledge written into weights that only exist while reading.

Everything is hand-written NumPy with an analytic backward pass, verified by
finite differences in gradcheck_palimpsest.py.
"""

import numpy as np

DT = np.float32


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class PWConfig:
    def __init__(self, vocab, d, dk, dv, seq_len):
        self.vocab, self.d, self.dk, self.dv, self.seq_len = vocab, d, dk, dv, seq_len


class PalimpsestLM:
    def __init__(self, cfg, rng):
        self.cfg = cfg
        d, dk, dv, V = cfg.d, cfg.dk, cfg.dv, cfg.vocab
        s = 1.0 / np.sqrt(d)

        def w(*shape):
            return rng.normal(0.0, s, size=shape).astype(DT)

        self.p = {
            "E": w(V, d),
            "Wk": w(d, dk),
            "Wv": w(d, dv),
            "Wq": w(d, dk),
            "Wout": w(dv, V),
            "wg": w(d),
            "ww": w(d),
            "bg": np.array(1.0, DT),    # retain gate bias (near 1 = keep memory)
            "bw": np.array(0.0, DT),    # write gate bias
        }

    @property
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # ------------------------------------------------------------------ fwd
    def forward(self, x, tgt=None, mask=None):
        p, cfg = self.p, self.cfg
        dk, dv = cfg.dk, cfg.dv
        B, T = x.shape

        e = p["E"][x]                       # B,T,d
        k = e @ p["Wk"]                     # B,T,dk
        v = e @ p["Wv"]                     # B,T,dv
        q = e @ p["Wq"]                     # B,T,dk
        g = sigmoid(e @ p["wg"] + p["bg"])  # B,T
        w = sigmoid(e @ p["ww"] + p["bw"])  # B,T

        S = np.zeros((B, dv, dk), DT)
        prev = np.zeros((B, dk), DT)
        Ss = np.empty((B, T, dv, dk), DT)
        prevs = np.empty((B, T, dk), DT)
        for t in range(T):
            prevs[:, t] = prev
            S = g[:, t, None, None] * S + w[:, t, None, None] * (
                v[:, t, :, None] * prev[:, None, :]
            )
            Ss[:, t] = S
            prev = k[:, t]

        r = np.einsum("btdk,btk->btd", Ss, q)   # S_t @ q_t
        logits = r @ p["Wout"]                  # B,T,V

        cache = dict(x=x, e=e, k=k, v=v, q=q, g=g, w=w, Ss=Ss, prevs=prevs,
                     r=r, B=B, T=T)
        if tgt is None:
            return logits, cache

        V = cfg.vocab
        lg = logits.reshape(-1, V)
        t2 = tgt.reshape(-1)
        m2 = mask.reshape(-1).astype(DT)
        mx = lg.max(axis=1, keepdims=True)
        ex = np.exp(lg - mx)
        pr = ex / ex.sum(axis=1, keepdims=True)
        idx = np.arange(lg.shape[0])
        nll = -np.log(pr[idx, t2] + DT(1e-9))
        denom = m2.sum()
        loss = (m2 * nll).sum() / denom

        dlog = pr.copy()
        dlog[idx, t2] -= 1.0
        dlog *= (m2 / denom)[:, None]
        cache["dlogits"] = dlog.reshape(B, T, V)
        return loss, cache

    # ------------------------------------------------------------------ bwd
    def backward(self, cache):
        p, cfg = self.p, self.cfg
        dk, dv = cfg.dk, cfg.dv
        B, T = cache["B"], cache["T"]
        e, k, v, q = cache["e"], cache["k"], cache["v"], cache["q"]
        g, w = cache["g"], cache["w"]
        Ss, prevs, r = cache["Ss"], cache["prevs"], cache["r"]

        gd = {}
        dlogits = cache["dlogits"]
        gd["Wout"] = r.reshape(-1, dv).T @ dlogits.reshape(-1, cfg.vocab)
        dr = dlogits @ p["Wout"].T                       # B,T,dv

        dq = np.einsum("btdk,btd->btk", Ss, dr)          # B,T,dk
        dSs = np.einsum("btd,btk->btdk", dr, q)          # B,T,dv,dk

        dS = np.zeros((B, dv, dk), DT)
        dk_g = np.zeros((B, T, dk), DT)
        dv_g = np.zeros((B, T, dv), DT)
        dg_g = np.zeros((B, T), DT)
        dw_g = np.zeros((B, T), DT)
        dprev_used = np.zeros((B, T, dk), DT)

        for t in reversed(range(T)):
            dS = dS + dSs[:, t]
            Sprev = Ss[:, t - 1] if t > 0 else np.zeros((B, dv, dk), DT)
            dg_g[:, t] = (dS * Sprev).sum(axis=(1, 2))
            outer = v[:, t, :, None] * prevs[:, t][:, None, :]   # B,dv,dk
            dw_g[:, t] = (dS * outer).sum(axis=(1, 2))
            dv_g[:, t] = w[:, t, None] * np.einsum(
                "bdk,bk->bd", dS, prevs[:, t])
            dprev_used[:, t] = w[:, t, None] * np.einsum(
                "bdk,bd->bk", dS, v[:, t])
            dS = g[:, t, None, None] * dS

        for t in range(1, T):            # prev_key_t = k_{t-1}
            dk_g[:, t - 1] += dprev_used[:, t]

        er = e.reshape(-1, cfg.d)
        dpre_g = dg_g * g * (1.0 - g)          # through the sigmoid
        dpre_w = dw_g * w * (1.0 - w)
        gd["Wk"] = er.T @ dk_g.reshape(-1, dk)
        gd["Wv"] = er.T @ dv_g.reshape(-1, dv)
        gd["Wq"] = er.T @ dq.reshape(-1, dk)
        gd["wg"] = er.T @ dpre_g.reshape(-1)
        gd["ww"] = er.T @ dpre_w.reshape(-1)
        gd["bg"] = np.array(dpre_g.sum(), DT)
        gd["bw"] = np.array(dpre_w.sum(), DT)

        de = (dk_g @ p["Wk"].T + dv_g @ p["Wv"].T + dq @ p["Wq"].T
              + dpre_g[:, :, None] * p["wg"] + dpre_w[:, :, None] * p["ww"])
        dE = np.zeros_like(p["E"])
        np.add.at(dE, cache["x"], de)
        gd["E"] = dE
        return gd


# ---------------------------------------------------------------------------
# streaming recall task: [k1 v1 ... kN vN | kq vq], score the vq prediction
# ---------------------------------------------------------------------------
def make_recall_batch(rng, B, N, K):
    assert N <= K, "need N distinct keys from a key alphabet of size K"
    # distinct keys per stream (no duplicate-key ambiguity)
    keys = np.argsort(rng.random((B, K)), axis=1)[:, :N] + 1
    vals = rng.integers(K + 1, 2 * K + 1, size=(B, N))
    qidx = rng.integers(0, N, size=B)
    full = np.empty((B, 2 * N + 2), dtype=np.int64)
    full[:, 0:2 * N:2] = keys
    full[:, 1:2 * N:2] = vals
    full[:, 2 * N] = keys[np.arange(B), qidx]
    full[:, 2 * N + 1] = vals[np.arange(B), qidx]
    inp = full[:, :-1]
    tgt = full[:, 1:].copy()
    mask = np.zeros_like(tgt)
    mask[:, -1] = 1
    return inp, tgt, mask


def eval_recall(model, rng, N, K, B=256, chunk=32):
    correct = total = 0
    done = 0
    while done < B:
        b = min(chunk, B - done)
        inp, tgt, _ = make_recall_batch(rng, b, N, K)
        logits, _ = model.forward(inp)
        pred = logits[:, -1, :].argmax(axis=-1)
        correct += int((pred == tgt[:, -1]).sum())
        total += b
        done += b
    return correct / total


# ---------------------------------------------------------------------------
# exact capacity law (no training): linear associative memory, Hebbian vs delta
# ---------------------------------------------------------------------------
def capacity_experiment(d, N, writer="delta", beta=0.5, window=None, trials=5, seed=0):
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(trials):
        keys = rng.normal(size=(N, d))
        vals = rng.normal(size=(N, d))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True) + 1e-9
        vals /= np.linalg.norm(vals, axis=1, keepdims=True) + 1e-9
        S = np.zeros((d, d))
        start = 0 if window is None else max(0, N - window)
        for i in range(start, N):
            ki, vi = keys[i], vals[i]
            if writer == "hebbian":
                S += np.outer(vi, ki)
            else:                                  # delta rule: error-correcting
                S += beta * np.outer(vi - S @ ki, ki)
        reads = keys @ S.T                         # (N,d)
        sims = reads @ vals.T
        pred = sims.argmax(axis=1)
        accs.append(float((pred == np.arange(N)).mean()))
    return float(np.mean(accs))
