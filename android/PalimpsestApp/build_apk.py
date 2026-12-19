#!/usr/bin/env python3
"""Build the Palimpsest Android APK offline, without Gradle or AndroidX.

Toolchain used (all local, no network):
  * Android NDK clang  -> libpalimpsest.so (arm64-v8a baseline; x86_64 + AVX2)
  * javac              -> Pal.class, MainActivity.class (plain framework Java)
  * d8                 -> classes.dex
  * aapt2              -> manifest + assets/model-int8.plm + resources.arsc
  * zipfile            -> add classes.dex and lib/<abi>/libpalimpsest.so
  * zipalign, apksigner-> aligned, debug-signed APK

Environment overrides: ANDROID_SDK_ROOT, ANDROID_NDK_HOME, JAVA_HOME, PAL_BUILD_TOOLS,
PAL_OUT (default build/android/apk), PAL_X86_64_BASELINE=1 to drop -mavx2 on x86_64.

Usage: python android/PalimpsestApp/build_apk.py
Output: <PAL_OUT>/palimpsest-1.0-debug.apk
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = HERE / "src" / "me" / "nishantpaudel" / "palimpsest"
C_DIR = ROOT / "palimpsest_ai" / "c"
MODEL = ROOT / "models" / "palimpsest-tiny-stories" / "model-int8.plm"
OUT = Path(os.environ.get("PAL_OUT", ROOT / "build" / "android" / "apk"))
SDK = Path(os.environ.get("ANDROID_SDK_ROOT", Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk"))
NDK = Path(os.environ.get("ANDROID_NDK_HOME", Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "ndk" / "android-ndk-r27c"))
JAVA_HOME = Path(os.environ.get("JAVA_HOME", r"C:\Program Files\Microsoft\jdk-17.0.20.101-hotspot"))


def run(cmd: list[str], *, shell: bool = False) -> None:
    print("+", " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], shell=shell)
    if r.returncode != 0:
        raise SystemExit(f"command failed with exit code {r.returncode}")


def find_build_tools() -> Path:
    want = os.environ.get("PAL_BUILD_TOOLS")
    if want:
        return Path(want)
    for name in ("34.0.0", "35.0.0", "36.0.0", "36.1.0", "37.0.0"):
        p = SDK / "build-tools" / name
        if p.is_dir():
            return p
    raise SystemExit("no Android build-tools found")


def android_jar() -> Path:
    for name in ("android-34", "android-35", "android-36"):
        p = SDK / "platforms" / name / "android.jar"
        if p.is_file():
            return p
    raise SystemExit("no platforms/android-3x/android.jar found")


def main() -> None:
    if not MODEL.is_file():
        raise SystemExit(f"missing model asset: {MODEL}")
    clang = NDK / "toolchains" / "llvm" / "prebuilt" / "windows-x86_64" / "bin" / "clang.exe"
    if not clang.is_file():
        raise SystemExit(f"missing NDK clang: {clang}")
    bt = find_build_tools()
    jar = android_jar()
    javac = JAVA_HOME / "bin" / "javac.exe"
    if not javac.is_file():
        raise SystemExit(f"missing javac: {javac}")

    OUT.mkdir(parents=True, exist_ok=True)
    stage = OUT / "stage"
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    lib_dir = stage / "lib"
    cls_dir = stage / "classes"
    dex_dir = stage / "dex"
    assets_dir = stage / "assets"
    for d in (lib_dir / "arm64-v8a", lib_dir / "x86_64", cls_dir, dex_dir, assets_dir):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL, assets_dir / MODEL.name)

    # 1) Native libraries. arm64-v8a: baseline NEON; dotprod/sdot is runtime-gated
    #    (pal_cpu_features uses getauxval, falls back to /proc/cpuinfo
    #    "asimddp", and enters a target("+dotprod") function only when present).
    common = ["-O3", "-std=c11", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror"]
    sources = [str(C_DIR / "palimpsest.c"), str(C_DIR / "palimpsest_jni.c"), "-lm"]
    run([clang, "--target=aarch64-linux-android26", *common, *sources,
         "-o", lib_dir / "arm64-v8a" / "libpalimpsest.so"])
    # x86_64: JNI + CLI emulator builds pass -mavx2 (the Wear OS x86_64 image
    # advertises AVX2); set PAL_X86_64_BASELINE=1 for a portable scalar build.
    x64_flags = [] if os.environ.get("PAL_X86_64_BASELINE") == "1" else ["-mavx2"]
    run([clang, "--target=x86_64-linux-android26", *common, *x64_flags, *sources,
         "-o", lib_dir / "x86_64" / "libpalimpsest.so"])

    # 2) Java -> classes -> classes.dex
    java_files = [str(SRC / "Pal.java"), str(SRC / "MainActivity.java")]
    run([javac, "-encoding", "UTF-8", "-source", "8", "-target", "8", "-Xlint:-options",
         "-classpath", jar, "-d", cls_dir, *java_files])
    classes = sorted(str(p) for p in cls_dir.rglob("*.class"))
    run([bt / "d8.bat", "--lib", jar, "--output", dex_dir, *classes])

    # 3) Manifest + assets -> base APK
    base = OUT / "base-unaligned.apk"
    run([bt / "aapt2.exe", "link", "-o", base, "-I", jar,
         "--manifest", HERE / "AndroidManifest.xml", "-A", assets_dir,
         "--min-sdk-version", "26", "--target-sdk-version", "34",
         "--version-code", "1", "--version-name", "1.0"])

    # 4) Add classes.dex and native libraries
    full = OUT / "base-unaligned-full.apk"
    with zipfile.ZipFile(base) as zin, zipfile.ZipFile(full, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.write(dex_dir / "classes.dex", "classes.dex", compress_type=zipfile.ZIP_DEFLATED)
        for abi in ("arm64-v8a", "x86_64"):
            zout.write(lib_dir / abi / "libpalimpsest.so",
                       f"lib/{abi}/libpalimpsest.so", compress_type=zipfile.ZIP_DEFLATED)

    # 5) Align + sign (debug key at ~/.android/debug.keystore)
    aligned = OUT / "palimpsest-1.0-aligned.apk"
    final = OUT / "palimpsest-1.0-debug.apk"
    run([bt / "zipalign.exe", "-f", "4", full, aligned])
    keystore = Path.home() / ".android" / "debug.keystore"
    run([bt / "apksigner.bat", "sign", "--ks", keystore, "--ks-pass", "pass:android",
         "--key-pass", "pass:android", "--v2-signing-enabled", "true",
         "--out", final, aligned])
    run([bt / "apksigner.bat", "verify", "--verbose", final])
    print(f"\nbuilt {final} ({final.stat().st_size:,} bytes)")


if __name__ == "__main__":
    sys.exit(main())
