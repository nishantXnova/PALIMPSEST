"""Drop one Palimpsest layer into an otherwise standard transformer block.

The adoption path is not "replace the whole stack".  Replace the *long-range
slot* in one block, leave every other layer alone, and keep the rest of your
training recipe.  `PalimpsestAttention(x)` has the same call signature and
output shape as a normal attention module, so the swap is one line.

    python examples/hybrid_layer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsest_ai import PalimpsestAttention


class Block(nn.Module):
    """Pre-norm transformer block with a swappable attention module."""

    def __init__(self, d_model: int, n_head: int, d_ff: int, memory: bool) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        if memory:
            # Fast-weight state: O(1) in sequence length.
            self.attn = PalimpsestAttention(d_model, n_head, rule="hebbian", chunk_size=64)
        else:
            # Normal causal self-attention for the local / dense layers.
            self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.memory = memory

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        if self.memory:
            a = self.attn(h)
        else:
            # Standard causal mask for the dense layer.
            T = h.shape[1]
            mask = torch.triu(torch.full((T, T), float("-inf"), device=h.device), diagonal=1)
            a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class HybridLM(nn.Module):
    """Two blocks: one dense, one Palimpsest.  Embedding and head unchanged."""

    def __init__(self, vocab: int = 256, d_model: int = 128, n_head: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(
            [
                Block(d_model, n_head, 4 * d_model, memory=False),
                Block(d_model, n_head, 4 * d_model, memory=True),
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


def main() -> None:
    torch.manual_seed(0)
    model = HybridLM()
    print(
        f"hybrid model: {sum(p.numel() for p in model.parameters()):,} params "
        f"(layer 0 dense, layer 1 Palimpsest)"
    )

    # A simple periodic next-token task: this is a plumbing demo, not a claim.
    pattern = torch.tensor(list(b"the quick brown fox jumps over the lazy dog. "))
    ids = pattern.repeat(40)[None]
    x, y = ids[:, :-1], ids[:, 1:]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for step in range(60):
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"  step {step + 1:>2}  loss {loss.item():.4f}")

    memory_block = model.blocks[1]
    print(
        "the Palimpsest layer keeps a fixed "
        f"{memory_block.attn.head_dim**2 * memory_block.attn.n_head * 4 / 1024:.1f} KiB "
        "state per stream, independent of context length"
    )


if __name__ == "__main__":
    main()
