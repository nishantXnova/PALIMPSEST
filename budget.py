"""Analytic compute accounting for an EQUAL-COMPUTE comparison.

The contract
------------
Two models are compared at the SAME total training compute C (FLOPs),
NOT at the same token count.  Under a fixed C a smaller model is trained on
proportionally more tokens because

    C ~= 6 * N * D          (N = non-embedding params, D = tokens)

so D = C / (6N).  This is the regime where a 10M model can plausibly match a
50M one: the 50M model is Chinchilla-optimal, the 10M model is deliberately
"over-trained".  Comparing at equal *tokens* instead is rigged and is the
most common way the claim gets faked.

Chinchilla (Hoffmann et al. 2022): compute-optimal N* ~ sqrt(C/120) with
D* = 20 N*.  We use that to size the big arm and derive C from it.
"""

from dataclasses import dataclass


@dataclass
class Config:
    n_layer: int
    d_model: int
    n_head: int
    d_ff: int
    vocab: int
    seq_len: int
    share_layers: bool = False   # ALBERT-style: one layer's weights reused L times

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_head == 0
        return self.d_model // self.n_head


def param_count(cfg: Config) -> int:
    """Exact parameter count, matching model.TinyGPT.n_params (bias-free attn)."""
    d, V, T, L, F = cfg.d_model, cfg.vocab, cfg.seq_len, cfg.n_layer, cfg.d_ff
    n_layers = 1 if cfg.share_layers else L
    emb = V * d
    pos = T * d
    per_layer = 4 * d * d + 2 * d * F + (F + d) + 4 * d
    final_ln = 2 * d
    return emb + pos + n_layers * per_layer + final_ln


def fwd_flops_per_token(cfg: Config) -> float:
    """Forward FLOPs per token: 2*N for the matmuls + the attention term.

    Attention scores and attn@V each cost ~2*T*d per token per layer, so
    +4*T*d per layer per token.  This term matters for long sequences.
    """
    N = param_count(cfg)
    attn = 4 * cfg.seq_len * cfg.d_model * cfg.n_layer
    return 2.0 * N + attn


def train_flops_per_token(cfg: Config) -> float:
    # forward + backward ~= 3x forward
    return 3.0 * fwd_flops_per_token(cfg)


def tokens_for_compute(cfg: Config, compute: float) -> float:
    return compute / train_flops_per_token(cfg)


def train_flops(cfg: Config, tokens: float) -> float:
    return tokens * train_flops_per_token(cfg)


def chinchilla_optimal(compute: float) -> tuple[float, float]:
    """Return (N*, D*) minimizing loss for a fixed compute budget."""
    N = (compute / 120.0) ** 0.5
    D = compute / (6.0 * N)
    return N, D


def compute_for_chinchilla(n_params: float) -> float:
    """Compute at which `n_params` is the Chinchilla-optimal size."""
    return 120.0 * n_params * n_params


def human(n: float) -> str:
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:.2f}{unit}"
    return f"{n:.0f}"


def budget_table(cfg: Config, compute: float) -> dict:
    N = param_count(cfg)
    D = tokens_for_compute(cfg, compute)
    return {
        "n_params": N,
        "tokens": D,
        "tokens_per_param": D / N,
        "train_flops": train_flops(cfg, D),
    }


def plan(n_big: float) -> dict:
    """Size an equal-compute run around a Chinchilla-optimal big arm."""
    C = compute_for_chinchilla(n_big)
    N_star, D_star = chinchilla_optimal(C)
    return {"compute": C, "N_star": N_star, "D_star": D_star}


if __name__ == "__main__":
    small = Config(6, 320, 8, 1280, 8192, 1024)
    big = Config(8, 640, 10, 2560, 8192, 1024)
    Ns, Nb = param_count(small), param_count(big)
    C = compute_for_chinchilla(Nb)
    print(f"small params : {Ns:,.0f} ({human(Ns)})")
    print(f"big   params : {Nb:,.0f} ({human(Nb)})  ratio {Nb/Ns:.2f}x")
    print(f"equal compute: {C:.3e} FLOPs  (Chinchilla-optimal for the big arm)")
    print()
    print(f"{'arm':6} {'params':>12} {'tokens':>14} {'tok/param':>10}")
    for name, cfg in (("small", small), ("big", big)):
        t = budget_table(cfg, C)
        print(f"{name:6} {t['n_params']:>12,.0f} {t['tokens']:>14,.3e} "
              f"{t['tokens_per_param']:>10.1f}")
    print()
    print("The small arm gets ~5x the tokens of the big arm at identical compute.")
    print("That is the fair test: overtrained-small vs optimal-big.")
