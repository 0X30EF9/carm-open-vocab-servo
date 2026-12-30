#!/usr/bin/env python3
"""Lightweight HTTP SmolVLA Inference Server on X99 GPU for Sim2Real control."""
import argparse
import base64
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_smolvla_sim import load_trained_smolvla

POLICY = None
PRE = None
POST = None
DEFAULT_TASK = "Pick up the green cube and lift it."


class VlaHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"ok": True, "device": "cuda", "task": DEFAULT_TASK})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            jpg = base64.b64decode(req["image_jpeg_b64"])
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Invalid JPEG image")
            if bgr.shape[:2] != (400, 640):
                bgr = cv2.resize(bgr, (640, 400), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            state = np.asarray(req["state_7d"], dtype=np.float32)
            assert state.shape == (7,), f"Expected 7D state, got {state.shape}"
            task = str(req.get("task") or DEFAULT_TASK)

            t0 = time.perf_counter()
            POLICY.reset()
            batch = {
                "observation.images.wrist": torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.0),
                "observation.state": torch.from_numpy(state.copy()),
                "task": task,
            }
            with torch.inference_mode():
                chunk = POST(POLICY.predict_action_chunk(PRE(batch)))[0].cpu().numpy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._send_json(200, {
                "ok": True,
                "infer_ms": round(dt_ms, 1),
                "chunk_shape": list(chunk.shape),
                "actions": np.round(chunk, 5).tolist(),
            })
        except Exception as e:
            self._send_json(400, {"ok": False, "error": str(e)})


def main():
    global POLICY, PRE, POST
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path(__file__).resolve().parent / "checkpoints/smolvla_carm_a3_v7")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    print(f"[SERVER] Loading SmolVLA from {args.ckpt}...", flush=True)
    POLICY, PRE, POST = load_trained_smolvla(args.ckpt)
    print(f"[SERVER] Ready on http://{args.host}:{args.port}/predict", flush=True)
    HTTPServer((args.host, args.port), VlaHandler).serve_forever()


if __name__ == "__main__":
    main()
