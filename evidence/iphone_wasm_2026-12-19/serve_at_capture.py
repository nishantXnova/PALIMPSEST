#!/usr/bin/env python3
"""Serve the browser WebAssembly harness on the LAN and save posted results.

Usage (from the repo root):

    python examples/wasm_runtime/serve.py --port 8099 \
        --out build/iphone_wasm_20261219

Routes:
  /                       examples/wasm_runtime/index.html
  /pal.wasm               build/wasm/pal.wasm (from build_wasm.py)
  /models/<name>          models/palimpsest-tiny-stories/<name> (int8, fp32)
  POST /results           JSON body from the page; saved to --out with raw
                          logits decoded to logits_<name>.f32 and SHA-256s.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import pathlib
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE = HERE / "index.html"
WASM = ROOT / "build" / "wasm" / "pal.wasm"
MODELS = ROOT / "models" / "palimpsest-tiny-stories"
ALLOWED_MODELS = {"model-int8.plm", "model.plm"}


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.0.1", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


class Handler(BaseHTTPRequestHandler):
    server_version = "PalimpsestWasm/1.0"
    out_dir: pathlib.Path
    lock = threading.Lock()

    def log_message(self, fmt, *args):  # keep console output compact
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        sys.stdout.write(f"[{stamp}] {fmt % args}\n")
        sys.stdout.flush()

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/pal.wasm":
            if not WASM.exists():
                self._send(404, b"build/wasm/pal.wasm missing; run build_wasm.py", "text/plain")
            else:
                self._send(200, WASM.read_bytes(), "application/wasm")
        elif path.startswith("/models/"):
            name = path[len("/models/"):]
            if name not in ALLOWED_MODELS:
                self._send(404, b"unknown model", "text/plain")
            else:
                data = (MODELS / name).read_bytes()
                self._send(200, data, "application/octet-stream")
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/results":
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 8 * 1024 * 1024:
                self._send(413, b"bad size", "text/plain")
                return
            raw = self.rfile.read(n)
            doc = json.loads(raw.decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._send(400, json.dumps({"ok": False, "error": str(e)}).encode(), "application/json")
            return
        with self.lock:
            out_dir = self.out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            meta = {
                "received_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "remote_addr": self.client_address[0],
                "user_agent": self.headers.get("User-Agent", ""),
                "content_bytes": n,
            }
            doc["server_received"] = meta
            logits = doc.pop("logits_b64", {}) or {}
            files = {}
            for name, b64text in logits.items():
                data = base64.b64decode(b64text)
                safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
                fname = f"logits_{safe}.f32"
                fpath = out_dir / fname
                tmp = fpath.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(fpath)
                files[name] = {
                    "file": fname,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            doc["logits_files"] = files
            remote = meta["remote_addr"].replace(".", "-")
            saved = f"results_{stamp}_{remote}.json"
            tmp = out_dir / (saved + ".tmp")
            tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            tmp.replace(out_dir / saved)
            latest = out_dir / "results_latest.json"
            latest.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            with open(out_dir / "results_index.txt", "a", encoding="utf-8") as f:
                f.write(f"{meta['received_utc']} {meta['remote_addr']} {saved} {meta['user_agent']}\n")
        print("saved", saved, "bytes", n, "logits", {k: v["bytes"] for k, v in files.items()})
        self._send(200, json.dumps({"ok": True, "saved": saved}).encode(), "application/json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--out", default=str(ROOT / "build" / "wasm_results"))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not WASM.exists():
        print(f"error: {WASM} missing; run examples/wasm_runtime/build_wasm.py first", file=sys.stderr)
        return 1
    Handler.out_dir = out_dir
    ip = lan_ip()
    info = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lan_ip": ip,
        "port": args.port,
        "url": f"http://{ip}:{args.port}/",
        "out_dir": str(out_dir),
        "pal_wasm_sha256": hashlib.sha256(WASM.read_bytes()).hexdigest(),
        "pal_wasm_bytes": WASM.stat().st_size,
    }
    (out_dir / "server_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("serving", PAGE)
    print("wasm   ", WASM)
    print("out    ", out_dir)
    print("open on the phone:", info["url"])
    sys.stdout.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
