"""Raxen-v3 live demo: one sentence in, Raxen's real output back.

POST /api/understand   {"text": "..."}  ->  {"result": {...}, "ms": 3.1}
GET  /api/understand                    ->  {"ok": true}   (wakes the server up)

The model file is fetched from the Raxen-v3 model repo when the server starts and is
checked against its SHA-256 fingerprint before use.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "model"
ONNX = "raxen-v3.onnx"
ONNX_URL = "https://huggingface.co/raxenlabs/Raxen-v3/resolve/main/raxen-v3.onnx"
ONNX_SHA256 = "e14b3dc387e299c07dc52baa52e2fc0426fac59f69ab47ac3dde7c8541e10e94"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _model_folder():
    if (HERE / ONNX).exists():                       # local copy (for testing on your own machine)
        return HERE
    folder = Path(tempfile.gettempdir()) / "raxen-v3"
    folder.mkdir(exist_ok=True)
    target = folder / ONNX
    if not (target.exists() and _sha256(target) == ONNX_SHA256):
        req = urllib.request.Request(os.environ.get("RAXEN_ONNX_URL") or ONNX_URL)
        token = os.environ.get("HF_TOKEN")
        if token:                                    # only needed while the model repo is private
            req.add_header("Authorization", f"Bearer {token}")
        part = folder / (ONNX + ".part")
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if _sha256(part) != ONNX_SHA256:
            part.unlink()
            raise RuntimeError("raxen-v3.onnx did not match its fingerprint; refusing to load it")
        part.replace(target)
    for name in ("tokenizer.json", "labels.json"):
        shutil.copyfile(HERE / name, folder / name)
    return folder


sys.path.insert(0, str(HERE))
from raxen import Raxen  # noqa: E402

raxen = Raxen(_model_folder())
raxen("warm up")

MAX_CHARS = 300
MAX_BODY = 4096


class handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"ok": True})

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                return self._send(413, {"error": "That sentence is too long."})
            body = json.loads(self.rfile.read(size) or b"{}")
            text = str(body.get("text") or "").strip()[:MAX_CHARS]
        except (ValueError, AttributeError):
            return self._send(400, {"error": "Bad request."})
        t0 = time.perf_counter()
        result = raxen(text)
        ms = (time.perf_counter() - t0) * 1000
        self._send(200, {"result": result, "ms": round(ms, 2)})

    def log_message(self, *args):
        pass  # don't log what people type
