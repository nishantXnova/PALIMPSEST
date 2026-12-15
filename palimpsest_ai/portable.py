"""Portable single-file model export for the dependency-free native runtime.

Format v1 (magic ``PALMDL1``) is intentionally as simple as the streaming state
format in :mod:`palimpsest_ai.state_io`:

    offset  size  field
    0       8     magic = b"PALMDL1\\n"
    8       4     header_len, uint32 little-endian
    12      8     payload_len, uint64 little-endian
    20      4     crc32, uint32 little-endian over header bytes + payload bytes
    24      H     UTF-8 JSON header
    24+H    P     contiguous little-endian row-major float32 tensor payload

The JSON header contains the architecture config (``vocab_size``, ``d_model``,
``n_layer``, ``n_head``, ``d_ff``, flags, ...) and a flat tensor table.  Each
tensor entry has ``name``, ``dtype`` (``"float32"``), ``shape``, ``offset`` and
``nbytes``.  The payload is the model's ``state_dict`` in row-major order, so
``palimpsest_ai/c/palimpsest.c`` can run inference token-by-token with no
PyTorch, Python, pickled objects, or third-party libraries.

Native runtime v1 executes the Hebbian fast-weight rule.  Exporting a delta or
gated-delta checkpoint raises ``ValueError`` rather than writing a file the C
runtime cannot execute.  The C runtime is deliberately small and portable: it
is a starting point for CPU/Android/edge builds, not a replacement for the
PyTorch training stack.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import tempfile
import zlib
from typing import Any

import torch

MODEL_MAGIC = b"PALMDL1\n"
MODEL_FORMAT = "palimpsest-model"
MODEL_VERSION = 1
MODEL_LAYOUT = "contiguous-row-major"
_HEADER = struct.Struct("<8sIQI")


def _float32_bytes(t: torch.Tensor) -> bytes:
    """Copy a tensor to fresh aligned CPU storage as raw float32 bytes."""
    if sys.byteorder != "little":
        raise RuntimeError("portable model format v1 requires a little-endian host")
    if not isinstance(t, torch.Tensor):
        raise TypeError("model state contains a non-tensor value")
    if t.is_complex():
        raise ValueError("portable model format v1 does not support complex tensors")
    cpu = torch.empty(tuple(t.shape), dtype=torch.float32, device="cpu")
    cpu.copy_(t.detach())
    # Copy raw bytes in C.  `bytes(cpu.untyped_storage())` iterates from Python
    # and is orders of magnitude slower on a multi-megabyte model.
    nbytes = cpu.numel() * cpu.element_size()
    buf = bytearray(nbytes)
    if nbytes:
        ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buf), cpu.data_ptr(), nbytes)
    return bytes(buf)


def dumps_portable(model: Any) -> bytes:
    """Serialize a ``PalimpsestForCausalLM`` to portable ``PALMDL1`` bytes."""
    if sys.byteorder != "little":
        raise RuntimeError("portable model format v1 requires a little-endian host")
    cfg = model.config
    if cfg.rule != "hebbian":
        raise ValueError(
            "native runtime v1 supports rule='hebbian' only, "
            f"got rule={cfg.rule!r}; train/use the PyTorch path for delta rules"
        )

    state_dict = model.state_dict()
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state entry {name!r} is not a tensor")
        raw = _float32_bytes(tensor)
        entries.append(
            {
                "name": name,
                "dtype": "float32",
                "shape": [int(x) for x in tensor.shape],
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)
    payload = b"".join(chunks)

    header = {
        "format": MODEL_FORMAT,
        "version": MODEL_VERSION,
        "endian": "little",
        "layout": MODEL_LAYOUT,
        "config": cfg.to_dict(),
        "tensors": entries,
    }
    header_bytes = json.dumps(
        header, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    # Padding the JSON header with spaces keeps the payload 8-byte aligned for
    # direct float access on strict-alignment CPUs (the parser ignores trailing
    # whitespace).  The C runtime still copies into aligned storage defensively.
    pad = (-(24 + len(header_bytes))) % 8
    if pad:
        header_bytes += b" " * pad
    crc = zlib.crc32(header_bytes)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return _HEADER.pack(MODEL_MAGIC, len(header_bytes), len(payload), crc) + header_bytes + payload


def export_portable(model: Any, path: str | os.PathLike[str]) -> str:
    """Write a portable ``PALMDL1`` model file atomically and return ``path``."""
    data = dumps_portable(model)
    path_str = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path_str)) or "."
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=directory, prefix=".palmodal-", suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path_str)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return path_str
