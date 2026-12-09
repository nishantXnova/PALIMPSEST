"""Palimpsest in ~60 seconds on CPU: train, generate, stream.

    python examples/quickstart.py

No downloads, no GPU.  This is a tiny model on a tiny corpus; it exists to show
the API and the constant-memory path, not to produce good text.  See
`docs/QUICKSTART.md` for a real TinyStories run.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsest_ai import ByteTokenizer, PalimpsestConfig, PalimpsestForCausalLM

CORPUS = (
    "The lamp was still on when she came home. She put the key on the table, "
    "filled the kettle, and listened to the rain. The house was old, but it "
    "remembered every winter. In the morning the garden would be white, and "
    "the same small bird would wait on the same wet branch.\n"
) * 240


def main() -> None:
    torch.manual_seed(0)
    tok = ByteTokenizer()
    ids = torch.tensor(tok.encode(CORPUS), dtype=torch.long)
    seq_len = 128
    print(f"corpus: {ids.numel():,} bytes")

    config = PalimpsestConfig(
        vocab_size=256,
        d_model=128,
        n_layer=2,
        n_head=4,
        d_ff=512,
        chunk_size=64,
        rule="hebbian",
        use_position_embeddings=False,
    )
    model = PalimpsestForCausalLM(config)
    print(
        f"model: {model.num_parameters():,} params, "
        f"state {model.state_bytes() / 1024:.1f} KiB, "
        f"rule={config.rule}"
    )

    def batch(n: int = 4):
        starts = torch.randint(0, ids.numel() - seq_len - 1, (n,))
        x = torch.stack([ids[int(s) : int(s) + seq_len + 1] for s in starts])
        # Causal LM labels are the input ids; the model shifts them internally.
        x = x[:, :-1]
        return x, x

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    model.train()
    started = time.time()
    for step in range(120):
        x, y = batch()
        loss = model(x, labels=y).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"  step {step + 1:>3}  loss {loss.item():.4f}")
    print(f"trained in {time.time() - started:.1f}s")

    model.eval()
    prompt = "The lamp was "
    out = model.generate(
        torch.tensor([tok.encode(prompt)]),
        max_new_tokens=80,
        do_sample=True,
        temperature=0.8,
        top_k=40,
    )
    print("\ngenerated:\n" + tok.decode(out[0].tolist()))

    # The point: chunked streaming is exact, and the state does not grow.
    x = ids[:512][None]
    with torch.no_grad():
        full = model(x).logits
        logits, state = model.stream(x[:, :128], None)
        rest = [logits]
        for start in range(128, 512, 128):
            logits, state = model.stream(x[:, start : start + 128], state)
            rest.append(logits)
        streamed = torch.cat(rest, dim=1)
    diff = (full - streamed).abs().max().item()
    print(f"\nstream == full: max |diff| = {diff:.2e} over 512 tokens")
    print(f"carried state: {state.memory_bytes() / 1024:.1f} KiB (constant)")
    print("stream another 4,096 tokens...")
    with torch.no_grad():
        for _ in range(32):
            _, state = model.stream(torch.randint(0, 256, (1, 128)), state)
    print(f"state after 4,608 tokens: {state.memory_bytes() / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
