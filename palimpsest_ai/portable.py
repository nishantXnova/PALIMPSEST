"""Portable single-file model export for the dependency-free native runtime.

Format v1 (magic ``PALMDL1``) is intentionally as simple as the streaming state
format in :mod:`palimpsest_ai.state_io`:

    offset  size  field
    0       8     magic = b"PALMDL1\\n"
    8       4     header_len, uint32 little-endian
    12      8     payload_len, uint64 little-endian
    20      4     crc32, uint32 little-endian over header bytes + payload bytes
    24      H     UTF-8 JSON header
    24+H    P     contiguous little-endian row-major tensor payload

The JSON header contains the architecture config (``vocab_size``, ``d_model``,
``n_layer``, ``n_head``, ``d_ff``, flags, ...) and a flat tensor table.  Each
tensor entry has ``name``, ``dtype``, ``shape``, ``offset`` and ``nbytes``.
The payload is the model's ``state_dict`` in row-major order, so
``palimpsest_ai/c/palimpsest.c`` can run inference token-by-token with no
PyTorch, Python, pickled objects, or third-party libraries.

Two weight encodings are supported by the C runtime:

* ``float32`` — the original lossless export;
* ``int8`` per-row symmetric quantization (``quantize="int8"``) — 2-D weight
  matrices are stored as int8 plus one float32 scale per output row.  The C
  runtime keeps weights quantized and dequantizes during matvec, cutting the
  model file and resident weight memory by roughly 4x.  Activations, biases,
  norms and recurrent state stay fp32.

The C runtime executes the Hebbian, delta and gated-delta fast-weight rules
(``legacy-delta`` is training/research-only and rejected).  Exporting a
``legacy-delta`` checkpoint raises ``ValueError``.  Use :func:`load_portable`
to load a ``PALMDL1`` file back into PyTorch (quantized weights are dequantized
on load) for evaluation or generation.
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
_SUPPORTED_RULES = ("hebbian", "delta", "gated-delta")
_QUANT_MODES = (None, False, "none", "int8", True)


def _raw_bytes(t: torch.Tensor) -> bytes:
    """Copy a tensor to fresh CPU storage and return raw little-endian bytes."""
    if sys.byteorder != "little":
        raise RuntimeError("portable model format v1 requires a little-endian host")
    if not isinstance(t, torch.Tensor):
        raise TypeError("model state contains a non-tensor value")
    if t.is_complex():
        raise ValueError("portable model format v1 does not support complex tensors")
    cpu = torch.empty(tuple(t.shape), dtype=t.dtype, device="cpu")
    cpu.copy_(t.detach())
    # Copy raw bytes in C.  `bytes(cpu.untyped_storage())` iterates from Python
    # and is orders of magnitude slower on a multi-megabyte model.
    nbytes = cpu.numel() * cpu.element_size()
    buf = bytearray(nbytes)
    if nbytes:
        ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buf), cpu.data_ptr(), nbytes)
    return bytes(buf)


def _float32_bytes(t: torch.Tensor) -> bytes:
    """Copy a tensor to fresh aligned CPU storage as raw float32 bytes."""
    cpu = torch.empty(tuple(t.shape), dtype=torch.float32, device="cpu")
    cpu.copy_(t.detach())
    if sys.byteorder != "little":
        raise RuntimeError("portable model format v1 requires a little-endian host")
    nbytes = cpu.numel() * cpu.element_size()
    buf = bytearray(nbytes)
    if nbytes:
        ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buf), cpu.data_ptr(), nbytes)
    return bytes(buf)


def quantize_2d(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8 quantization of a 2-D float tensor.

    Returns ``(q, scales)`` where ``q`` is contiguous int8 with shape
    ``(rows, cols)`` and ``scales`` is float32 with shape ``(rows,)``.  Each
    row is dequantized as ``q[o].float() * scales[o]``; empty rows get scale 1
    so they dequantize to zero without NaN.
    """
    if not isinstance(t, torch.Tensor) or t.dim() != 2:
        raise ValueError("int8 quantization applies to 2-D weight matrices only")
    t32 = t.detach().to(device="cpu", dtype=torch.float32)
    max_abs = t32.abs().amax(dim=1)
    scales = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.round(t32 / scales[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), scales.to(torch.float32).contiguous()


def dumps_portable(model: Any, *, quantize: str | bool | None = None) -> bytes:
    """Serialize a ``PalimpsestForCausalLM`` to portable ``PALMDL1`` bytes.

    ``quantize=None`` (default) writes lossless float32 weights.
    ``quantize="int8"`` writes 2-D matrices as int8 with per-row float32 scales.
    """
    if sys.byteorder != "little":
        raise RuntimeError("portable model format v1 requires a little-endian host")
    if quantize not in _QUANT_MODES:
        raise ValueError(f"unsupported quantize mode {quantize!r}; expected None or 'int8'")
    use_int8 = quantize in ("int8", True)
    cfg = model.config
    if cfg.rule not in _SUPPORTED_RULES:
        raise ValueError(
            "native runtime supports rule='hebbian', 'delta' and 'gated-delta', "
            f"got rule={cfg.rule!r}; use the PyTorch path for this rule"
        )

    state_dict = model.state_dict()
    items: list[tuple[str, dict[str, Any], bytes]] = []
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state entry {name!r} is not a tensor")
        shape = [int(x) for x in tensor.shape]
        if use_int8 and tensor.dim() == 2:
            if tensor.is_complex():
                raise ValueError("portable model format v1 does not support complex tensors")
            q, scales = quantize_2d(tensor)
            qraw = _raw_bytes(q)
            sraw = _raw_bytes(scales)
            scale_name = f"{name}.scales"
            items.append(
                (
                    name,
                    {
                        "name": name,
                        "dtype": "int8",
                        "shape": shape,
                        "offset": 0,
                        "nbytes": len(qraw),
                        "scales": scale_name,
                    },
                    qraw,
                )
            )
            items.append(
                (
                    scale_name,
                    {
                        "name": scale_name,
                        "dtype": "float32",
                        "shape": [shape[0]],
                        "offset": 0,
                        "nbytes": len(sraw),
                    },
                    sraw,
                )
            )
        else:
            raw = _float32_bytes(tensor)
            items.append(
                (
                    name,
                    {
                        "name": name,
                        "dtype": "float32",
                        "shape": shape,
                        "offset": 0,
                        "nbytes": len(raw),
                    },
                    raw,
                )
            )

    items.sort(key=lambda item: item[0])
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for _sort_name, entry, raw in items:
        entry["offset"] = offset
        entries.append(entry)
        chunks.append(raw)
        offset += len(raw)
    payload = b"".join(chunks)

    header: dict[str, Any] = {
        "format": MODEL_FORMAT,
        "version": MODEL_VERSION,
        "endian": "little",
        "layout": MODEL_LAYOUT,
        "tokenizer": "byte" if cfg.vocab_size == 256 else "ids",
        "config": cfg.to_dict(),
        "tensors": entries,
    }
    if use_int8:
        header["quantization"] = "int8-per-row"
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


def export_portable(
    model: Any,
    path: str | os.PathLike[str],
    *,
    quantize: str | bool | None = None,
) -> str:
    """Write a portable ``PALMDL1`` model file atomically and return ``path``."""
    data = dumps_portable(model, quantize=quantize)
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


def loads_portable(data: bytes) -> Any:
    """Deserialize ``PALMDL1`` bytes into an eval-mode PyTorch model.

    Quantized tensors are dequantized with their per-row scales on load.  This
    is intended for evaluation/inspection; the C runtime keeps weights int8.
    """
    from .config import PalimpsestConfig
    from .model import PalimpsestForCausalLM

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("loads_portable expects bytes-like data")
    raw = bytes(data)
    if len(raw) < _HEADER.size:
        raise ValueError("portable model is truncated (smaller than its fixed header)")
    magic, header_len, payload_len, crc = _HEADER.unpack_from(raw, 0)
    if magic != MODEL_MAGIC:
        raise ValueError("not a portable PALMDL1 model (bad magic)")
    if header_len == 0:
        raise ValueError("portable model has an empty JSON header")
    start = _HEADER.size
    header_end = start + header_len
    payload_end = header_end + payload_len
    if payload_end != len(raw):
        raise ValueError(
            f"portable model length mismatch: header says {payload_end} bytes, file has {len(raw)}"
        )
    header_bytes = raw[start:header_end]
    payload = raw[header_end:payload_end]
    got_crc = zlib.crc32(header_bytes)
    got_crc = zlib.crc32(payload, got_crc) & 0xFFFFFFFF
    if got_crc != crc:
        raise ValueError(f"portable model checksum mismatch: expected {crc:08x}, got {got_crc:08x}")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"portable model has invalid JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("portable model JSON header must be an object")
    if header.get("format") != MODEL_FORMAT:
        raise ValueError(f"unexpected model format: {header.get('format')!r}")
    if header.get("version") != MODEL_VERSION:
        raise ValueError(f"unsupported model format version: {header.get('version')!r}")
    if header.get("endian") != "little":
        raise ValueError(f"unsupported model endianness: {header.get('endian')!r}")
    if header.get("layout") != MODEL_LAYOUT:
        raise ValueError(f"unsupported model layout: {header.get('layout')!r}")
    if sys.byteorder != "little":
        raise RuntimeError("portable model format v1 requires a little-endian host")
    cfg_dict = header.get("config")
    if not isinstance(cfg_dict, dict):
        raise ValueError("portable model header has no config object")
    entries = header.get("tensors")
    if not isinstance(entries, list):
        raise ValueError("portable model header has no tensor list")

    dtype_map = {"float32": torch.float32, "int8": torch.int8}
    parsed: dict[str, torch.Tensor] = {}
    int8_refs: list[tuple[str, str]] = []
    expected_offset = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("portable model tensor entry must be an object")
        name = entry.get("name")
        dtype_name = entry.get("dtype")
        shape = entry.get("shape")
        offset = entry.get("offset")
        nbytes = entry.get("nbytes")
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid tensor name: {name!r}")
        if dtype_name not in dtype_map:
            raise ValueError(f"unsupported tensor dtype: {dtype_name!r}")
        if (
            not isinstance(shape, list)
            or not shape
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in shape)
        ):
            raise ValueError(f"invalid shape for tensor {name}: {shape!r}")
        itemsize = 4 if dtype_name == "float32" else 1
        expected_bytes = itemsize
        for dim in shape:
            expected_bytes *= dim
        if not isinstance(nbytes, int) or nbytes != expected_bytes:
            raise ValueError(
                f"tensor {name} nbytes={nbytes!r} does not match shape/dtype ({expected_bytes} bytes)"
            )
        if not isinstance(offset, int) or offset != expected_offset:
            raise ValueError(
                f"tensor {name} offset={offset!r} is not contiguous (expected {expected_offset})"
            )
        expected_offset += nbytes
        if nbytes == 0:
            tensor = torch.empty(shape, dtype=dtype_map[dtype_name], device="cpu")
        else:
            buf = bytearray(payload[offset : offset + nbytes])
            tensor = torch.frombuffer(buf, dtype=dtype_map[dtype_name]).reshape(shape).clone()
        parsed[name] = tensor
        if dtype_name == "int8":
            if len(shape) != 2:
                raise ValueError(f"int8 tensor {name} must be 2-D")
            scale_name = entry.get("scales")
            if not isinstance(scale_name, str) or scale_name not in {
                e.get("name") for e in entries if isinstance(e, dict)
            }:
                raise ValueError(f"int8 tensor {name} is missing its scales tensor")
            int8_refs.append((name, scale_name))
    if expected_offset != len(payload):
        raise ValueError(
            f"tensor payload is {len(payload)} bytes, header accounts for {expected_offset}"
        )

    scale_names = {scale_name for _name, scale_name in int8_refs}
    state_dict: dict[str, torch.Tensor] = {}
    for name, tensor in parsed.items():
        if name not in scale_names:
            state_dict[name] = tensor
    for name, scale_name in int8_refs:
        q = parsed[name]
        scales = parsed[scale_name]
        if scales.shape != (q.shape[0],) or scales.dtype != torch.float32:
            raise ValueError(
                f"scales for {name} must be float32 shape ({q.shape[0]},), got "
                f"{scales.dtype} {tuple(scales.shape)}"
            )
        state_dict[name] = q.to(torch.float32) * scales.reshape(-1, 1)

    config = PalimpsestConfig.from_dict(cfg_dict)
    model = PalimpsestForCausalLM(config)
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def load_portable(path: str | os.PathLike[str]) -> Any:
    """Read a ``PALMDL1`` file and return an eval-mode PyTorch model."""
    with open(path, "rb") as f:
        return loads_portable(f.read())
