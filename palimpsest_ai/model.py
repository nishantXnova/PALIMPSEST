"""Palimpsest causal language model with a transformers-style API."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PalimpsestConfig
from .kernel import PalimpsestAttention


@dataclass
class PalimpsestState:
    """Carried inference state: one `(S, prev)` pair per layer."""

    per_layer: list[Any]
    batch_size: int
    position_offset: int = 0

    def memory_bytes(self) -> int:
        total = 0
        for item in self.per_layer:
            if item is None:
                continue
            for tensor in item:
                total += tensor.numel() * tensor.element_size()
        return total

    def to(self, device: str | torch.device) -> PalimpsestState:
        """Move the carried state to another device, in place."""
        self.per_layer = [
            None if item is None else tuple(t.to(device) for t in item) for item in self.per_layer
        ]
        return self

    def detach_(self) -> PalimpsestState:
        """Cut the autograd graph (call between chunks of a long stream)."""
        self.per_layer = [
            None if item is None else tuple(t.detach() for t in item) for item in self.per_layer
        ]
        return self

    def save(self, path: str) -> str:
        """Persist a stream as portable, zero-pickle ``PALSTS1`` bytes.

        The fixed-size state can be resumed in Python/PyTorch or read directly
        by the dependency-free C runtime (``palimpsest_ai/c/``).  The format is
        self-describing (JSON header + contiguous float payload + CRC32), so an
        always-on session survives a process or runtime hand-off.  Old
        torch-saved state files still load through ``load()`` for compatibility.
        """
        from .state_io import save_state

        return save_state(self, path)

    @classmethod
    def load(
        cls,
        path: str,
        map_location: str | torch.device = "cpu",
    ) -> PalimpsestState:
        """Load portable ``PALSTS1`` state, or a legacy torch-saved state file."""
        from .state_io import STATE_MAGIC, loads_state, read_state

        raw = read_state(path)
        if raw.startswith(STATE_MAGIC):
            return loads_state(raw, map_location=map_location)
        data = torch.load(path, map_location=map_location, weights_only=True)
        return cls(
            per_layer=data["per_layer"],
            batch_size=int(data["batch_size"]),
            position_offset=int(data.get("position_offset", 0)),
        )

    @property
    def device(self) -> torch.device:
        for item in self.per_layer:
            if item is not None:
                return item[0].device
        return torch.device("cpu")


@dataclass
class PalimpsestModelOutput:
    last_hidden_state: torch.Tensor
    past_state: PalimpsestState | None = None


@dataclass
class PalimpsestCausalLMOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor
    past_state: PalimpsestState | None = None


class PalimpsestMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, activation: str = "gelu") -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = {"gelu": nn.GELU(), "relu": nn.ReLU()}[activation]
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class PalimpsestBlock(nn.Module):
    """Pre-norm block: fast-weight attention + MLP, both residual."""

    def __init__(self, config: PalimpsestConfig) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.self_attn = PalimpsestAttention(
            config.d_model,
            config.n_head,
            rule=config.rule,
            chunk_size=config.chunk_size,
            retention_gate_bias=config.retention_gate_bias,
            write_gate_bias=config.write_gate_bias,
        )
        self.post_attention_layernorm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.mlp = PalimpsestMLP(config.d_model, config.d_ff, config.hidden_act)

    def forward(self, x, sel=None):
        x = x + self.self_attn(self.input_layernorm(x), sel)
        return x + self.mlp(self.post_attention_layernorm(x))

    def stream(self, x, state=None, sel=None):
        a, state = self.self_attn.forward_stream(self.input_layernorm(x), state, sel)
        x = x + a
        return x + self.mlp(self.post_attention_layernorm(x)), state


class PalimpsestModel(nn.Module):
    """The backbone: embeddings, N blocks, final norm. Returns hidden states."""

    def __init__(self, config: PalimpsestConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = (
            nn.Embedding(config.max_position_embeddings, config.d_model)
            if config.use_position_embeddings
            else None
        )
        self.write_selector = (
            nn.Linear(config.d_model, config.n_head) if config.use_write_selector else None
        )
        if self.write_selector is not None:
            nn.init.zeros_(self.write_selector.weight)
            nn.init.constant_(self.write_selector.bias, config.write_selector_bias)
        self.layers = nn.ModuleList([PalimpsestBlock(config) for _ in range(config.n_layer)])
        self.norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)

    def _selector(self, h):
        if self.write_selector is None:
            return None
        sel = torch.sigmoid(self.write_selector(h))
        if self.config.hard_write_selector:
            sel = (sel > 0.5).to(sel.dtype)
        return sel

    def forward(self, input_ids: torch.LongTensor) -> PalimpsestModelOutput:
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be (B, T), got {tuple(input_ids.shape)}")
        h = self.embed_tokens(input_ids)
        sel = self._selector(h)
        if self.pos_embed is not None:
            T = input_ids.shape[1]
            if T > self.config.max_position_embeddings:
                raise ValueError("sequence longer than max_position_embeddings")
            h = h + self.pos_embed(torch.arange(T, device=input_ids.device))[None]
        for layer in self.layers:
            h = layer(h, sel)
        return PalimpsestModelOutput(last_hidden_state=self.norm(h))

    def stream(
        self,
        input_ids: torch.LongTensor,
        state: PalimpsestState | None = None,
    ) -> tuple[torch.Tensor, PalimpsestState]:
        """Constant-memory forward. Carries one state pair per layer.

        Works for the Hebbian, delta and gated-delta writes.  `legacy-delta`
        is a research-only per-token scan and is rejected here.
        """
        if self.config.rule == "legacy-delta":
            raise ValueError(
                "streaming supports hebbian, delta and gated-delta; call "
                f"forward() for rule={self.config.rule!r}"
            )
        B, T = input_ids.shape
        if state is None:
            state = PalimpsestState([None] * len(self.layers), B, 0)
        elif state.batch_size != B:
            raise ValueError(f"state batch_size={state.batch_size} does not match input batch={B}")
        if T == 0:
            empty = torch.empty(
                B,
                0,
                self.config.d_model,
                device=input_ids.device,
                dtype=self.embed_tokens.weight.dtype,
            )
            return empty, state

        h = self.embed_tokens(input_ids)
        sel = self._selector(h)
        if self.pos_embed is not None:
            end = state.position_offset + T
            if end > self.config.max_position_embeddings:
                raise ValueError("sequence longer than max_position_embeddings")
            pos = torch.arange(state.position_offset, end, device=input_ids.device)
            h = h + self.pos_embed(pos)[None]

        for i, layer in enumerate(self.layers):
            h, state.per_layer[i] = layer.stream(h, state.per_layer[i], sel)

        state.position_offset += T
        return self.norm(h), state


class PalimpsestForCausalLM(nn.Module):
    """A transformers-style causal LM.

    ```python
    from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM

    model = PalimpsestForCausalLM(PalimpsestConfig())
    out = model(input_ids, labels=input_ids)
    out.loss.backward()
    ```
    """

    def __init__(self, config: PalimpsestConfig) -> None:
        super().__init__()
        self.config = config
        self.model = PalimpsestModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    # -- properties ------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def num_parameters(self, only_trainable: bool = True) -> int:
        params = self.parameters()
        if only_trainable:
            params = (p for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def state_bytes(self) -> int:
        """Bytes of recurrent state at inference (fp32), independent of T."""
        return self.config.n_layer * self.config.state_bytes_per_layer

    # -- forward ---------------------------------------------------------
    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_state: PalimpsestState | None = None,
        use_cache: bool = False,
        position_offset: int | None = None,
    ) -> PalimpsestCausalLMOutput:
        if attention_mask is not None:
            if bool((attention_mask == 0).any()):
                raise NotImplementedError(
                    "padding masks are not supported by the recurrent state; "
                    "feed contiguous tokens instead"
                )

        use_stream = past_state is not None or (
            use_cache and self.config.rule in ("hebbian", "delta", "gated-delta")
        )
        if use_stream:
            if position_offset is not None:
                if past_state is None:
                    past_state = self.init_state(input_ids.shape[0], input_ids.device)
                past_state.position_offset = position_offset
            h, state = self.model.stream(input_ids, past_state)
            logits = self.lm_head(h)
        else:
            h = self.model(input_ids).last_hidden_state
            logits = self.lm_head(h)
            state = None

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return PalimpsestCausalLMOutput(loss=loss, logits=logits, past_state=state)

    # -- streaming -------------------------------------------------------
    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
    ) -> PalimpsestState:
        """Allocate an empty fp32 state for `batch_size` independent streams."""
        cfg = self.config
        device = device if device is not None else self.device
        h = cfg.head_dim
        per_layer = [
            (
                torch.zeros(batch_size, cfg.n_head, h, h, device=device),
                torch.zeros(batch_size, cfg.n_head, h, device=device),
            )
            for _ in range(cfg.n_layer)
        ]
        return PalimpsestState(per_layer, batch_size, 0)

    def stream(
        self,
        input_ids: torch.LongTensor,
        state: PalimpsestState | None = None,
    ) -> tuple[torch.Tensor, PalimpsestState]:
        """Feed a chunk; returns `(logits, state)`. O(1) memory per call."""
        h, state = self.model.stream(input_ids, state)
        return self.lm_head(h), state

    # -- generation ------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 32,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> torch.LongTensor:
        if input_ids.shape[1] == 0:
            raise ValueError("generate needs at least one prompt token")
        if eos_token_id is None and self.config.eos_token_id >= 0:
            eos_token_id = self.config.eos_token_id

        was_training = self.training
        self.eval()
        try:
            if self.config.rule == "legacy-delta":
                return self._generate_full(
                    input_ids,
                    max_new_tokens,
                    do_sample,
                    temperature,
                    top_k,
                    top_p,
                    eos_token_id,
                )
            return self._generate_stream(
                input_ids,
                max_new_tokens,
                do_sample,
                temperature,
                top_k,
                top_p,
                eos_token_id,
            )
        finally:
            self.train(was_training)

    def _generate_stream(
        self, input_ids, max_new_tokens, do_sample, temperature, top_k, top_p, eos
    ):
        logits, state = self.stream(input_ids, None)
        out = input_ids
        for _ in range(max_new_tokens):
            next_token = self._sample(logits[:, -1, :], do_sample, temperature, top_k, top_p)
            out = torch.cat([out, next_token[:, None]], dim=1)
            if eos is not None and bool((next_token == eos).all()):
                break
            logits, state = self.stream(next_token[:, None], state)
        return out

    def _generate_full(self, input_ids, max_new_tokens, do_sample, temperature, top_k, top_p, eos):
        out = input_ids
        for _ in range(max_new_tokens):
            logits = self(out).logits
            next_token = self._sample(logits[:, -1, :], do_sample, temperature, top_k, top_p)
            out = torch.cat([out, next_token[:, None]], dim=1)
            if eos is not None and bool((next_token == eos).all()):
                break
        return out

    @staticmethod
    def _sample(logits, do_sample, temperature, top_k, top_p):
        if not do_sample:
            return logits.argmax(dim=-1)
        logits = logits.float() / max(float(temperature), 1e-5)
        if top_k is not None and top_k > 0:
            k = min(int(top_k), logits.size(-1))
            kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
        if top_p is not None and 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = probs.cumsum(dim=-1)
            remove = cumulative > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    # -- persistence -----------------------------------------------------
    def save_pretrained(self, save_directory: str) -> str:
        os.makedirs(save_directory, exist_ok=True)
        self.config.save_pretrained(save_directory)
        torch.save(self.state_dict(), os.path.join(save_directory, "model.pt"))
        return save_directory

    def save_portable(self, path: str, *, quantize: str | bool | None = None) -> str:
        """Export one self-contained ``PALMDL1`` file for the native C runtime.

        Weights are stored with a JSON architecture header and CRC32.  By
        default tensors are little-endian float32; pass ``quantize="int8"`` to
        store 2-D matrices as per-row symmetric int8 (about 4x smaller).  No
        pickle, PyTorch, or Python is needed to load it: compile
        ``palimpsest_ai/c/palimpsest.c`` and run on CPU/Android.  The native
        runtime executes the Hebbian, delta and gated-delta rules;
        ``legacy-delta`` raises ``ValueError``.
        """
        from .portable import export_portable

        return export_portable(self, path, quantize=quantize)

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        map_location: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        **kwargs,
    ) -> PalimpsestForCausalLM:
        config = PalimpsestConfig.from_pretrained(path)
        model = cls(config)
        weights = os.path.join(path, "model.pt")
        if not os.path.exists(weights):
            alternative = os.path.join(path, "pytorch_model.bin")
            if os.path.exists(alternative):
                weights = alternative
            else:
                raise FileNotFoundError(f"no model.pt or pytorch_model.bin in {path!r}")
        state_dict = torch.load(weights, map_location=map_location, weights_only=True)
        model.load_state_dict(state_dict)
        if dtype is not None:
            model.to(dtype)
        return model

    # -- legacy checkpoints ----------------------------------------------
    @classmethod
    def from_legacy_state_dict(
        cls, config: PalimpsestConfig, state_dict: dict
    ) -> PalimpsestForCausalLM:
        """Load a checkpoint saved by the research `t4_experiment.LM`.

        Maps `E`, `blocks.i.ln1/ln2/attn.wk/wv/wq/o/wg/ww`, `mlp.0/2`,
        `lnf`, `head`, `wn` to the transformers-style names.
        """
        import re

        out = {}
        for key, value in state_dict.items():
            key = key.replace("E.weight", "model.embed_tokens.weight")
            key = key.replace("pos.weight", "model.pos_embed.weight")
            key = key.replace("wn.", "model.write_selector.")
            key = key.replace("lnf.", "model.norm.")
            key = key.replace("head.", "lm_head.")
            key = re.sub(r"blocks\.(\d+)\.ln1\.", r"model.layers.\1.input_layernorm.", key)
            key = re.sub(r"blocks\.(\d+)\.ln2\.", r"model.layers.\1.post_attention_layernorm.", key)
            for old, new in (
                ("wk", "k_proj"),
                ("wv", "v_proj"),
                ("wq", "q_proj"),
                ("o", "o_proj"),
                ("wg", "g_proj"),
                ("ww", "w_proj"),
            ):
                key = re.sub(
                    rf"blocks\.(\d+)\.attn\.{old}\.",
                    rf"model.layers.\1.self_attn.{new}.",
                    key,
                )
            key = re.sub(r"blocks\.(\d+)\.mlp\.0\.", r"model.layers.\1.mlp.fc1.", key)
            key = re.sub(r"blocks\.(\d+)\.mlp\.2\.", r"model.layers.\1.mlp.fc2.", key)
            out[key] = value

        model = cls(config)
        missing, unexpected = model.load_state_dict(out, strict=False)
        if unexpected:
            raise ValueError(f"unexpected legacy keys: {unexpected}")
        if missing:
            warnings.warn(f"legacy checkpoint is missing: {missing}", stacklevel=2)
        return model
