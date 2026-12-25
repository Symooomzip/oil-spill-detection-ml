"""Runs the segmentation networks for the website, on AWS Lambda behind a Function URL.

    POST /?model=UMamba   body: 224 x 224 x 3 bytes, RGB
    -> 224 x 224 bytes, the oil probability of each pixel from 0 to 255 (gzip)
    GET /                 wakes the function up, so the first photo is quick

Images are kept in memory only while they are processed. Nothing is stored or logged.
For development, `python deploy/aws/server.py` serves the same thing on http://localhost:9000.
"""
import base64
import gzip
import json
import os
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

SIDE = 224
DEFAULT = "UMamba"
HERE = Path(__file__).resolve().parent
FOLDERS = [HERE / "models", HERE.parents[1] / "docs" / "models"] if len(HERE.parents) > 1 else [HERE / "models"]
MODELS = {f.stem: f for folder in reversed(FOLDERS) for f in folder.glob("*.onnx")}
ORIGINS = os.environ.get("ALLOWED_ORIGINS", "http://localhost:8000").split(",")
PER_IP_PER_HOUR = int(os.environ.get("PER_IP_PER_HOUR", "200"))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
recent = defaultdict(deque)


@lru_cache(maxsize=None)
def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("THREADS", "2"))
    return ort.InferenceSession(str(MODELS[name]), options, providers=["CPUExecutionProvider"])


def predict(name, rgb):
    """Oil probability map (0 to 255) for raw RGB bytes."""
    image = np.frombuffer(rgb, np.uint8).reshape(SIDE, SIDE, 3).astype(np.float32) / 255
    tensor = ((image - MEAN) / STD).transpose(2, 0, 1)[None]
    oil = session(name).run(None, {"image": tensor})[0][0, 0]
    return np.rint(np.clip(oil, 0, 1) * 255).astype(np.uint8).tobytes()


def over_limit(ip):
    """A light brake per visitor. Each running copy of the function counts on its own."""
    now, calls = time.monotonic(), recent[ip]
    while calls and now - calls[0] > 3600:
        calls.popleft()
    calls.append(now)
    return len(calls) > PER_IP_PER_HOUR


def reply(status, body, kind="application/json"):
    data = gzip.compress(body, 5) if kind != "application/json" else body
    headers = {"Content-Type": kind, "Cache-Control": "no-store"}
    if data is not body:
        headers["Content-Encoding"] = "gzip"
    return {"statusCode": status, "headers": headers, "isBase64Encoded": True, "body": base64.b64encode(data).decode()}


def error(status, message):
    return reply(status, json.dumps({"error": message}).encode())


def handler(event, _context=None):
    http = event.get("requestContext", {}).get("http", {})
    if event.get("headers", {}).get("origin") not in ORIGINS:
        return error(403, "This service only answers the project website.")
    if http.get("method") == "GET":
        return reply(200, json.dumps({"models": sorted(MODELS)}).encode())
    if http.get("method") != "POST":
        return error(405, "Use POST.")
    name = (event.get("queryStringParameters") or {}).get("model", DEFAULT)
    if name not in MODELS:
        return error(404, "Unknown model.")
    if over_limit(http.get("sourceIp", "")):
        return error(429, "Too many images in one hour. Try again later.")
    body = event.get("body") or ""
    rgb = base64.b64decode(body) if event.get("isBase64Encoded") else body.encode("latin-1")
    if len(rgb) != SIDE * SIDE * 3:
        return error(400, f"Send exactly {SIDE} x {SIDE} RGB pixels.")
    return reply(200, predict(name, rgb), "application/octet-stream")


if DEFAULT in MODELS:
    predict(DEFAULT, bytes(SIDE * SIDE * 3))  # load and warm up before the first visitor


if __name__ == "__main__":
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qsl, urlsplit

    class Local(BaseHTTPRequestHandler):
        def answer(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            result = handler({
                "requestContext": {"http": {"method": self.command, "sourceIp": self.client_address[0]}},
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "queryStringParameters": dict(parse_qsl(urlsplit(self.path).query)),
                "isBase64Encoded": True, "body": base64.b64encode(data).decode()})
            self.send_response(result["statusCode"])
            for key, value in {**result["headers"], "Access-Control-Allow-Origin": ORIGINS[0]}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(base64.b64decode(result["body"]))

        do_GET = do_POST = answer

        def do_OPTIONS(self):  # on AWS the Function URL answers these
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", ORIGINS[0])
            self.send_header("Access-Control-Allow-Headers", "content-type")
            self.end_headers()

    print("Models:", ", ".join(sorted(MODELS)), "on http://localhost:9000")
    ThreadingHTTPServer(("127.0.0.1", 9000), Local).serve_forever()
