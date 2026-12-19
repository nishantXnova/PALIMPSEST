#!/usr/bin/env python3
"""Build the browser WebAssembly harness for the Palimpsest C runtime.

Requires Zig (0.16 tested; clang with a wasm32-wasi sysroot also works):

    python examples/wasm_runtime/build_wasm.py

Writes build/wasm/pal.wasm and prints its SHA-256. The wasm build is scalar
(no AVX2/NEON/SIMD): it exercises the same C runtime and PALMDL1 loader as the
native CLI/APK, not the native phone kernels.
"""
from __future__ import annotations

import hashlib
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = ROOT / "build" / "wasm"
OUT = OUT_DIR / "pal.wasm"
SOURCES = [
    ROOT / "palimpsest_ai" / "c" / "palimpsest.c",
    HERE / "pal_wasm.c",
]


def main() -> int:
    zig = shutil.which("zig")
    if not zig:
        print("error: zig not found on PATH", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        zig,
        "cc",
        "-target",
        "wasm32-wasi",
        "-O3",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-I",
        str(ROOT / "palimpsest_ai" / "c"),
        *[str(s) for s in SOURCES],
        "-Wl,--no-entry",
        "-Wl,--export-memory",
        "-o",
        str(OUT),
    ]
    print(" ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0:
        return proc.returncode
    data = OUT.read_bytes()
    print(f"built {OUT.relative_to(ROOT)} ({len(data)} bytes)")
    print(f"sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
