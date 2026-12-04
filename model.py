"""A tiny, dependency-free (NumPy) decoder-only transformer with manual backprop.

Why hand-roll it: the reference engine stays dependency-free (NumPy only), so
the equal-compute contract can be checked without a GPU, and the exact
oracle for the GPU ports is independent code. The protocol is scale-invariant,
so the reference engine can be small while the protocol stays honest.  Every
architectural "arm" the project might try (product-key memory, test-time
adaptation, weight sharing) plugs in here behind the same forward/backward
signature.

Design choices: pre-LN, bias-free attention, GELU MLP, weight-tied
unembedding, causal mask.  float32 by default; set model.DT = np.float64 for
gradient checking.
"""

import numpy as np

DT = np.float32
_C = 0.7978845608028654          # sqrt(2/pi)
_GELU_K = 0.044715


# ----------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------
def gelu(x):
    u = _C * (x + _GELU_K * x ** 3)
    t = np.tanh(u)
    return 0.5 * x * (1.0 + t)


def gelu_grad(x):
    u = _C * (x + _GELU_K * x ** 3)
    t = np.tanh(u)
    du = _C * (1.0 + 3.0 * _GELU_K * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def softmax_bwd(s, ds):
    return s * (ds - (ds * s).sum(axis=-1, keepdims=True))


def ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(var + eps)).astype(DT)
    xhat = xc * inv
    y = xhat * g + b
    return y, (xhat, inv, g)


def ln_bwd(dy, cache):
    xhat, inv, g = cache
    n = dy.shape[-1]
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axis=axes)
    db = dy.sum(axis=axes)
    dxhat = dy * g
    dx = (inv / n) * (
        n * dxhat
        - dxhat.sum(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True)
    )
    return dx, dg, db


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class TinyGPT:
    def __init__(self, cfg, rng, use_pos=True):
        self.cfg = cfg
        self.use_pos = use_pos
        d, F, V, T = cfg.d_model, cfg.d_ff, cfg.vocab, cfg.seq_len
        L = 1 if cfg.share_layers else cfg.n_layer
        scale = 1.0 / np.sqrt(d)

        def w(*shape):
            return rng.normal(0.0, scale, size=shape).astype(DT)

        p = {
            "E": w(V, d),
            "P": w(T, d),
            "fg": np.ones(d, DT),
            "fb": np.zeros(d, DT),
        }
        for l in range(L):
            p[f"Wq{l}"] = w(d, d)
            p[f"Wk{l}"] = w(d, d)
            p[f"Wv{l}"] = w(d, d)
            p[f"Wo{l}"] = w(d, d)
            p[f"W1{l}"] = w(d, F)
            p[f"mb1{l}"] = np.zeros(F, DT)
            p[f"W2{l}"] = w(F, d)
            p[f"mb2{l}"] = np.zeros(d, DT)
            p[f"l1g{l}"] = np.ones(d, DT)
            p[f"l1b{l}"] = np.zeros(d, DT)
            p[f"l2g{l}"] = np.ones(d, DT)
            p[f"l2b{l}"] = np.zeros(d, DT)
        self.p = p
        self._causal_cache = {}

    # -- helpers ------------------------------------------------------------
    def _idx(self, l):
        return 0 if self.cfg.share_layers else l

    def _causal(self, T):
        if T not in self._causal_cache:
            m = np.full((T, T), -1e9, dtype=DT)
            m = np.triu(m, k=1)
            self._causal_cache[T] = m
        return self._causal_cache[T]

    @property
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # -- forward ------------------------------------------------------------
    def forward(self, inp, tgt=None, mask=None):
        p, cfg = self.p, self.cfg
        B, T = inp.shape
        d, H, L = cfg.d_model, cfg.n_head, cfg.n_layer
        dh = d // H
        F = cfg.d_ff

        x = p["E"][inp] + (p["P"][:T] if self.use_pos else DT(0.0))
        causal = self._causal(T)
        caches = []

        for l in range(L):
            i = self._idx(l)
            a, ln1 = ln_fwd(x, p[f"l1g{i}"], p[f"l1b{i}"])
            q = a @ p[f"Wq{i}"]
            k = a @ p[f"Wk{i}"]
            v = a @ p[f"Wv{i}"]
            qh = q.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            kh = k.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            vh = v.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            scores = (qh @ kh.transpose(0, 1, 3, 2)) * DT(1.0 / np.sqrt(dh))
            scores = scores + causal
            att = softmax(scores)
            o = att @ vh                                   # (B,H,T,dh)
            o2 = o.transpose(0, 2, 1, 3).reshape(B, T, d)
            x = x + o2 @ p[f"Wo{i}"]

            m, ln2 = ln_fwd(x, p[f"l2g{i}"], p[f"l2b{i}"])
            h = m @ p[f"W1{i}"] + p[f"mb1{i}"]
            hg = gelu(h)
            x = x + hg @ p[f"W2{i}"] + p[f"mb2{i}"]

            caches.append(dict(a=a, qh=qh, kh=kh, vh=vh, att=att, o=o, o2=o2,
                               m=m, h=h, hg=hg, ln1=ln1, ln2=ln2))

        xf, lnf = ln_fwd(x, p["fg"], p["fb"])
        logits = xf @ p["E"].T                              # tied unembedding

        cache = dict(inp=inp, caches=caches, xf=xf, lnf=lnf, B=B, T=T)
        if tgt is None:
            return logits, cache

        # masked cross-entropy on the positions selected by `mask`
        V = cfg.vocab
        lg = logits.reshape(-1, V)
        t2 = tgt.reshape(-1)
        m2 = mask.reshape(-1).astype(DT)
        mx = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - mx)
        pr = e / e.sum(axis=1, keepdims=True)
        idx = np.arange(lg.shape[0])
        nll = -np.log(pr[idx, t2] + DT(1e-9))
        denom = m2.sum()
        loss = (m2 * nll).sum() / denom

        dlog = pr.copy()
        dlog[idx, t2] -= 1.0
        dlog *= (m2 / denom)[:, None]
        cache["dlogits"] = dlog.reshape(B, T, V)
        return loss, cache

    # -- backward -----------------------------------------------------------
    def backward(self, cache):
        p, cfg = self.p, self.cfg
        B, T = cache["B"], cache["T"]
        d, H, L = cfg.d_model, cfg.n_head, cfg.n_layer
        dh, F = d // H, cfg.d_ff
        g = {}

        def add(key, val):
            g[key] = g[key] + val if key in g else val

        dlogits = cache["dlogits"]
        xf = cache["xf"]
        add("E", dlogits.reshape(-1, cfg.vocab).T @ xf.reshape(-1, d))
        dxf = dlogits @ p["E"]
        dx, g["fg"], g["fb"] = ln_bwd(dxf, cache["lnf"])

        for l in reversed(range(L)):
            i = self._idx(l)
            c = cache["caches"][l]

            # --- MLP branch ---
            add(f"W2{i}", c["hg"].reshape(-1, F).T @ dx.reshape(-1, d))
            add(f"mb2{i}", dx.sum(axis=(0, 1)))
            dhg = dx @ p[f"W2{i}"].T
            dh_ = dhg * gelu_grad(c["h"])
            add(f"W1{i}", c["m"].reshape(-1, d).T @ dh_.reshape(-1, F))
            add(f"mb1{i}", dh_.sum(axis=(0, 1)))
            dm = dh_ @ p[f"W1{i}"].T
            dxm, dg2, db2 = ln_bwd(dm, c["ln2"])
            add(f"l2g{i}", dg2)
            add(f"l2b{i}", db2)
            dx = dx + dxm

            # --- attention branch ---
            add(f"Wo{i}", c["o2"].reshape(-1, d).T @ dx.reshape(-1, d))
            do2 = dx @ p[f"Wo{i}"].T
            do = do2.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            datt = do @ c["vh"].transpose(0, 1, 3, 2)
            dvh = c["att"].transpose(0, 1, 3, 2) @ do
            dscores = softmax_bwd(c["att"], datt)
            scale = DT(1.0 / np.sqrt(dh))
            dqh = (dscores @ c["kh"]) * scale
            dkh = (dscores.transpose(0, 1, 3, 2) @ c["qh"]) * scale
            dq = dqh.transpose(0, 2, 1, 3).reshape(B, T, d)
            dk = dkh.transpose(0, 2, 1, 3).reshape(B, T, d)
            dv = dvh.transpose(0, 2, 1, 3).reshape(B, T, d)
            add(f"Wq{i}", c["a"].reshape(-1, d).T @ dq.reshape(-1, d))
            add(f"Wk{i}", c["a"].reshape(-1, d).T @ dk.reshape(-1, d))
            add(f"Wv{i}", c["a"].reshape(-1, d).T @ dv.reshape(-1, d))
            da = (dq @ p[f"Wq{i}"].T + dk @ p[f"Wk{i}"].T + dv @ p[f"Wv{i}"].T)
            dxa, dg1, db1 = ln_bwd(da, c["ln1"])
            add(f"l1g{i}", dg1)
            add(f"l1b{i}", db1)
            dx = dx + dxa

        # embeddings: token scatter + positional slice
        add("E", np.zeros_like(p["E"]))
        np.add.at(g["E"], cache["inp"], dx)
        dP = np.zeros_like(p["P"])
        if self.use_pos:
            dP[:T] = dx.sum(axis=0)
        g["P"] = dP
        return g


# ----------------------------------------------------------------------------
# optimiser
# ----------------------------------------------------------------------------
class Adam:
    def __init__(self, model, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.model = model
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.t = 0

    def step(self, grads, clip=1.0):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-6)) if clip else 1.0
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for k, p in self.model.p.items():
            gk = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gk
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gk * gk
            mh = self.m[k] / c1
            vh = self.v[k] / c2
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
