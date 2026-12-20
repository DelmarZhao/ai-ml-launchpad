"""Minimal Phase 3 Python GPU worker demonstrating micro-batched inference."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import time
import torch


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16 if DEVICE.type == "cuda" else torch.float32)


class InferenceHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        batch_size = int(payload.get("batch_size", 1))

        t0 = time.perf_counter()
        x = torch.randn(batch_size, 1024, device=DEVICE, dtype=WEIGHTS.dtype)
        with torch.no_grad():
            _ = x @ WEIGHTS
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000

        body = json.dumps({"device": str(DEVICE), "batch_size": batch_size, "latency_ms": round(latency_ms, 3)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"Starting inference worker on http://127.0.0.1:8001 (device={DEVICE})")
    HTTPServer(("127.0.0.1", 8001), InferenceHandler).serve_forever()
