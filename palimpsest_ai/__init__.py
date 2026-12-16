"""Palimpsest: a fast-weight language model whose memory does not grow.

    from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM

    model = PalimpsestForCausalLM(PalimpsestConfig())
    out = model(input_ids, labels=input_ids)
    out.loss.backward()

Streaming (constant memory, unbounded context):

    state = model.init_state(batch_size=1, device="cuda")
    for chunk in chunks:
        logits, state = model.stream(chunk, state)
"""

from .config import PalimpsestConfig
from .kernel import PalimpsestAttention, chunk_delta, scan_delta
from .model import (
    PalimpsestBlock,
    PalimpsestCausalLMOutput,
    PalimpsestForCausalLM,
    PalimpsestMLP,
    PalimpsestModel,
    PalimpsestModelOutput,
    PalimpsestState,
)
from .portable import dumps_portable, export_portable, load_portable, loads_portable
from .state_io import (
    dumps_state,
    load_state,
    loads_state,
    read_state,
    save_state,
)
from .tokenizer import ByteTokenizer

__version__ = "0.1.0"

__all__ = [
    "PalimpsestConfig",
    "PalimpsestAttention",
    "PalimpsestBlock",
    "PalimpsestForCausalLM",
    "PalimpsestMLP",
    "PalimpsestModel",
    "PalimpsestCausalLMOutput",
    "PalimpsestModelOutput",
    "PalimpsestState",
    "ByteTokenizer",
    "chunk_delta",
    "scan_delta",
    "dumps_portable",
    "dumps_state",
    "export_portable",
    "load_portable",
    "loads_portable",
    "load_state",
    "loads_state",
    "read_state",
    "save_state",
    "__version__",
]
