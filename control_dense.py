"""The honest control.

Palimpsest looked good in S0, but the fair question is: does a plain dense
transformer -- with MORE parameters and full attention -- also length-generalise
on this task?  If it does, Palimpsest's advantage is memory (O(1) state vs
O(N) attention), not accuracy, and the writeup has to say so.

Both models train on N=8 streams and are scored on the SAME held-out batches
at N = 8, 16, 32, 64.
"""

import time

import numpy as np

from budget import Config
from model import Adam, TinyGPT
from palimpsest import PWConfig, PalimpsestLM, make_recall_batch

K = 64
N_TRAIN = 8


def train_dense(steps=800, seed=0):
    rng = np.random.default_rng(seed)
    cfg = Config(n_layer=2, d_model=64, n_head=4, d_ff=256,
                 vocab=2 * K + 1, seq_len=2 * 64 + 1)
    m = TinyGPT(cfg, rng, use_pos=False)     # content-based: can run any length
    opt = Adam(m, lr=3e-3)
    for _ in range(steps):
        inp, tgt, mask = make_recall_batch(rng, 64, N_TRAIN, K)
        loss, cache = m.forward(inp, tgt, mask)
        opt.step(m.backward(cache), clip=1.0)
    return m


def train_palimpsest(steps=800, seed=0):
    rng = np.random.default_rng(seed)
    cfg = PWConfig(vocab=2 * K + 1, d=64, dk=64, dv=64, seq_len=2 * N_TRAIN + 1)
    m = PalimpsestLM(cfg, rng)
    opt = Adam(m, lr=3e-3)
    for _ in range(steps):
        inp, tgt, mask = make_recall_batch(rng, 64, N_TRAIN, K)
        loss, cache = m.forward(inp, tgt, mask)
        opt.step(m.backward(cache), clip=1.0)
    return m, cfg


def make_eval(N, B=64, seed=999):
    rng = np.random.default_rng(seed + N)
    inp, tgt, _ = make_recall_batch(rng, B, N, K)
    return inp, tgt


def acc_on(model, inp, tgt):
    logits, _ = model.forward(inp)
    pred = logits[:, -1, :].argmax(axis=-1)
    return float((pred == tgt[:, -1]).mean())


if __name__ == "__main__":
    print("training dense control (full attention, no pos emb)...")
    t = time.time()
    dense = train_dense()
    print(f"  {time.time()-t:.1f}s")
    print("training palimpsest...")
    t = time.time()
    pal, pcfg = train_palimpsest()
    print(f"  {time.time()-t:.1f}s\n")

    print(f"{'N':>4} {'dense(attn)':>12} {'palimpsest':>11} {'winner':>8}")
    print("-" * 40)
    for N in (8, 16, 32, 64):
        inp, tgt = make_eval(N)
        da, pa = acc_on(dense, inp, tgt), acc_on(pal, inp, tgt)
        win = "palimpsest" if pa > da + 0.02 else ("dense" if da > pa + 0.02 else "tie")
        print(f"{N:>4} {da:>12.2f} {pa:>11.2f} {win:>8}")

    print(f"\ndense params      : {dense.n_params:,}  (full attention, O(N) memory)")
    print(f"palimpsest params : {pal.n_params:,}  "
          f"(state {pcfg.dk*pcfg.dv*4/1024:.0f} KB, O(1) memory)")
    print("\nIf dense keeps up, the honest claim is MEMORY, not accuracy.")
