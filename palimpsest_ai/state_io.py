"""Portable, zero-pickle serialization for Palimpsest streaming state.

Format v1 (magic ``PALSTS1``) is deliberately tiny so a CPU/Android/native
runtime can read it without Python or PyTorch:

    offset  size  field
    0       8     magic = b"PALSTS1\\n"
    8       4     header_len, uint32 little-endian
    12      8     payload_len, uint64 little-endian
    20      4     crc32, uint32 little-endian over header bytes + payload bytes
    24      H     UTF-8 JSON header
    24+H    P     contiguous little-endian row-major tensor payload

The JSON header stores ``format``, ``version``, ``endian``, ``layout``,
``batch_size``, ``position_offset``, ``n_layers`` and a flat tensor list. Each
tensor entry has ``name``, ``layer``, ``slot`` (``"S"`` or ``"prev"``),
``dtype``, ``shape``, ``offset`` and ``nbytes``. The state layout matches the
contiguous PyTorch tensors exactly, so a native runtime can point the C kernel
in ``palimpsest_ai/c/`` directly at the payload. No pickle, no torch archive.

Example::

    state.save("session.palstate")           # portable by default
    loaded = PalimpsestState.load("session.palstate")
    blob = dumps_state(state)                # in-memory bytes
    state2 = loads_state(blob)
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import tempfile
import zlib
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:  # pragma: no cover
    from .model import PalimpsestState

STATE_MAGIC = b"PALSTS1\n"
STATE_FORMAT = "palimpsest-state"
STATE_VERSION = 1
STATE_LAYOUT = "contiguous-row-major"
_HEADER = struct.Struct("<8sIQI")

_DTYPE_TO_NAME = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
}
_NAME_TO_DTYPE = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Copy a tensor to fresh CPU storage and return its raw little-endian bytes."""
    if sys.byteorder != "little":
        raise RuntimeError("portable state format v1 requires a little-endian host")
    if t.dtype not in _DTYPE_TO_NAME:
        raise ValueError(f"unsupported state tensor dtype: {t.dtype}")
    cpu = torch.empty(t.shape, dtype=t.dtype, device="cpu")
    cpu.copy_(t.detach())
    # C-level raw copy: Python `bytes(storage)` is far too slow at MiB scale.
    nbytes = cpu.numel() * cpu.element_size()
    buf = bytearray(nbytes)
    if nbytes:
        ctypes.memmove((ctypes.c_char * nbytes).from_buffer(buf), cpu.data_ptr(), nbytes)
    return bytes(buf)


def dumps_state(state: PalimpsestState) -> bytes:
    """Serialize a ``PalimpsestState`` into portable ``PALSTS1`` bytes.

    The file is deterministic for identical state tensors and metadata. It has
    no Python objects or pickle dependency and carries a CRC32 integrity check.
    """
    if sys.byteorder != "little":
        raise RuntimeError("portable state format v1 requires a little-endian host")
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for layer_idx, item in enumerate(state.per_layer):
        if item is None:
            continue
        if len(item) != 2:
            raise ValueError(
                f"layer {layer_idx} must carry an (S, prev) pair, got {len(item)} tensors"
            )
        for slot, tensor in zip(("S", "prev"), item, strict=True):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"layer {layer_idx} {slot} is not a torch.Tensor")
            raw = _tensor_bytes(tensor)
            entries.append(
                {
                    "name": f"layer{layer_idx}.{slot}",
                    "layer": layer_idx,
                    "slot": slot,
                    "dtype": _DTYPE_TO_NAME[tensor.dtype],
                    "shape": [int(x) for x in tensor.shape],
                    "offset": offset,
                    "nbytes": len(raw),
                }
            )
            chunks.append(raw)
            offset += len(raw)
    payload = b"".join(chunks)
    header = {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "endian": "little",
        "layout": STATE_LAYOUT,
        "batch_size": int(state.batch_size),
        "position_offset": int(state.position_offset),
        "n_layers": len(state.per_layer),
        "tensors": entries,
    }
    header_bytes = json.dumps(
        header, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    crc = zlib.crc32(header_bytes)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return _HEADER.pack(STATE_MAGIC, len(header_bytes), len(payload), crc) + header_bytes + payload


def _parse_header(data: bytes) -> tuple[dict[str, Any], bytes, int, int]:
    if len(data) < _HEADER.size:
        raise ValueError("portable state is truncated (smaller than its fixed header)")
    magic, header_len, payload_len, crc = _HEADER.unpack_from(data, 0)
    if magic != STATE_MAGIC:
        raise ValueError("not a portable PALSTS1 state (bad magic)")
    if header_len == 0:
        raise ValueError("portable state has an empty JSON header")
    start = _HEADER.size
    header_end = start + header_len
    payload_end = header_end + payload_len
    if payload_end != len(data):
        raise ValueError(
            f"portable state length mismatch: header says {payload_end} bytes, file has {len(data)}"
        )
    header_bytes = data[start:header_end]
    payload = data[header_end:payload_end]
    got_crc = zlib.crc32(header_bytes)
    got_crc = zlib.crc32(payload, got_crc) & 0xFFFFFFFF
    if got_crc != crc:
        raise ValueError(f"portable state checksum mismatch: expected {crc:08x}, got {got_crc:08x}")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"portable state has invalid JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("portable state JSON header must be an object")
    return header, payload, header_len, payload_len


def _validate_header(header: dict[str, Any], payload: bytes) -> None:
    if header.get("format") != STATE_FORMAT:
        raise ValueError(f"unexpected state format: {header.get('format')!r}")
    if header.get("version") != STATE_VERSION:
        raise ValueError(f"unsupported state format version: {header.get('version')!r}")
    if header.get("endian") != "little":
        raise ValueError(f"unsupported state endianness: {header.get('endian')!r}")
    if header.get("layout") != STATE_LAYOUT:
        raise ValueError(f"unsupported state layout: {header.get('layout')!r}")
    if sys.byteorder != "little":
        raise RuntimeError("portable state format v1 requires a little-endian host")

    for key in ("batch_size", "position_offset", "n_layers"):
        value = header.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"portable state header has invalid {key}: {value!r}")
    batch_size = header["batch_size"]
    n_layers = header["n_layers"]
    tensors = header.get("tensors")
    if not isinstance(tensors, list):
        raise ValueError("portable state header has no tensor list")

    expected_offset = 0
    seen: set[tuple[int, str]] = set()
    for entry in tensors:
        if not isinstance(entry, dict):
            raise ValueError("portable state tensor entry must be an object")
        layer = entry.get("layer")
        slot = entry.get("slot")
        dtype_name = entry.get("dtype")
        shape = entry.get("shape")
        offset = entry.get("offset")
        nbytes = entry.get("nbytes")
        if not isinstance(layer, int) or isinstance(layer, bool):
            raise ValueError(f"invalid tensor layer: {layer!r}")
        if not 0 <= layer < n_layers:
            raise ValueError(f"tensor layer {layer} is outside 0..{n_layers - 1}")
        if slot not in ("S", "prev"):
            raise ValueError(f"invalid tensor slot: {slot!r}")
        if (layer, slot) in seen:
            raise ValueError(f"duplicate tensor layer {layer} slot {slot!r}")
        seen.add((layer, slot))
        if dtype_name not in _NAME_TO_DTYPE:
            raise ValueError(f"unsupported tensor dtype name: {dtype_name!r}")
        if (
            not isinstance(shape, list)
            or not shape
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in shape)
        ):
            raise ValueError(f"invalid tensor shape: {shape!r}")
        if shape[0] != batch_size:
            raise ValueError(
                f"tensor shape {shape} batch dimension does not match batch_size {batch_size}"
            )
        itemsize = torch.empty((), dtype=_NAME_TO_DTYPE[dtype_name]).element_size()
        expected_bytes = itemsize
        for dim in shape:
            expected_bytes *= dim
        if not isinstance(nbytes, int) or nbytes != expected_bytes:
            raise ValueError(
                f"tensor {layer}.{slot} nbytes={nbytes!r} does not match shape/dtype "
                f"({expected_bytes} bytes)"
            )
        if not isinstance(offset, int) or offset != expected_offset:
            raise ValueError(
                f"tensor {layer}.{slot} offset={offset!r} is not contiguous "
                f"(expected {expected_offset})"
            )
        expected_offset += nbytes
    if expected_offset != len(payload):
        raise ValueError(
            f"tensor payload is {len(payload)} bytes, header accounts for {expected_offset}"
        )
    for layer in range(n_layers):
        has_s = (layer, "S") in seen
        has_prev = (layer, "prev") in seen
        if has_s != has_prev:
            raise ValueError(f"layer {layer} is missing its (S, prev) partner")


def loads_state(data: bytes, *, map_location: str | torch.device = "cpu") -> PalimpsestState:
    """Deserialize ``PALSTS1`` bytes into a ``PalimpsestState``."""
    from .model import PalimpsestState  # lazy: avoids an import cycle

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("loads_state expects bytes-like data")
    header, payload, _, _ = _parse_header(bytes(data))
    _validate_header(header, payload)
    batch_size = header["batch_size"]
    n_layers = header["n_layers"]
    by_layer: dict[int, dict[str, torch.Tensor]] = {}
    for entry in header["tensors"]:
        layer = entry["layer"]
        slot = entry["slot"]
        dt = _NAME_TO_DTYPE[entry["dtype"]]
        shape = tuple(entry["shape"])
        offset = entry["offset"]
        nbytes = entry["nbytes"]
        if nbytes == 0:
            tensor = torch.empty(shape, dtype=dt, device="cpu")
        else:
            raw = bytearray(payload[offset : offset + nbytes])
            tensor = torch.frombuffer(raw, dtype=dt).reshape(shape).clone()
        by_layer.setdefault(layer, {})[slot] = tensor
    per_layer = [
        None if layer not in by_layer else (by_layer[layer]["S"], by_layer[layer]["prev"])
        for layer in range(n_layers)
    ]
    state = PalimpsestState(per_layer, batch_size, header["position_offset"])
    if map_location is not None and torch.device(map_location).type != "cpu":
        state.to(map_location)
    return state


def save_state(state: PalimpsestState, path: str | os.PathLike[str]) -> str:
    """Write portable state atomically (temp file + rename) and return ``path``."""
    data = dumps_state(state)
    path_str = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path_str)) or "."
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=directory, prefix=".palstate-", suffix=".tmp", delete=False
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


def read_state(path: str | os.PathLike[str]) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def load_state(
    path: str | os.PathLike[str], *, map_location: str | torch.device = "cpu"
) -> PalimpsestState:
    """Load portable state from ``path``."""
    return loads_state(read_state(path), map_location=map_location)
