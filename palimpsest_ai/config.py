"""Configuration for Palimpsest models (transformers-style)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields


@dataclass
class PalimpsestConfig:
    """Hyper-parameters for a Palimpsest causal language model.

    The defaults reproduce the real-text arm quoted in FINDINGS.md: a 7.3M
    parameter, 4-layer, width-384 model trained on byte-level TinyStories at
    T=1,024.
    """

    vocab_size: int = 256
    d_model: int = 384
    n_layer: int = 4
    n_head: int = 6
    d_ff: int = 1536

    # Fast-weight kernel
    rule: str = "hebbian"  # "hebbian" | "delta" | "gated-delta"
    chunk_size: int = 64  # tokens per chunk; 128/256 can be faster on GPU

    # Write gating
    use_write_selector: bool = True
    write_selector_bias: float = 10.0  # sigmoid(10) ~ 1: start by writing everything
    hard_write_selector: bool = False  # binarise the selector at deployment

    # Per-head gate initialisation.  `None` keeps the reference defaults
    # (retention bias 1.0, write bias from the Linear default).  Checkpoints
    # trained with an explicit write bias (e.g. the long-document arm uses 0.0)
    # should record that value here so a fresh init matches the run.
    retention_gate_bias: float | None = None
    write_gate_bias: float | None = None

    # Positions. The headline result is position-free; enable only for parity
    # experiments that carried a learned absolute table.
    use_position_embeddings: bool = False
    max_position_embeddings: int = 8192

    # Head / embeddings
    tie_word_embeddings: bool = False
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"

    # Token ids (byte-level models have no specials by default)
    pad_token_id: int = -1
    bos_token_id: int = -1
    eos_token_id: int = -1

    # Bookkeeping
    architectures: list[str] = field(default_factory=lambda: ["PalimpsestForCausalLM"])
    model_type: str = "palimpsest"

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.rule not in ("hebbian", "delta", "gated-delta", "legacy-delta"):
            raise ValueError(f"unknown rule {self.rule!r}; expected hebbian, delta, gated-delta")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if self.hidden_act not in ("gelu", "relu"):
            raise ValueError(f"unknown hidden_act {self.hidden_act!r}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def state_bytes_per_layer(self) -> int:
        """Bytes of recurrent state per layer, at inference (fp32).

        Each head carries the fast-weight matrix `S` (head_dim x head_dim) and
        the previous key vector `prev` (head_dim) used to stitch chunks together
        exactly.  Both are fp32 and both are independent of sequence length.
        """
        h = self.head_dim
        return self.n_head * (h * h + h) * 4

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"

    def save_pretrained(self, save_directory: str) -> str:
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json_string())
        return path

    @classmethod
    def from_dict(cls, data: dict) -> PalimpsestConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_pretrained(cls, path: str, **kwargs) -> PalimpsestConfig:
        if os.path.isdir(path):
            path = os.path.join(path, "config.json")
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
