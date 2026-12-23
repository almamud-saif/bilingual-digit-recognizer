"""Bilingual Digit Recognizer - tiny standard-library server.

Serves the frontend and stores user-taught samples in data/learned.json
next to the project, so the app keeps learning from corrections.
No third-party packages needed.
"""

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DATA_DIR = ROOT / "data"
LEARNED_FILE = DATA_DIR / "learned.json"
LABELS = {f"{lang}_{d}" for lang in ("bangla", "english") for d in range(10)}
LOCK = threading.Lock()


def load_learned():
    try:
        data = json.loads(LEARNED_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [s for s in data if valid_sample(s)]
    except (OSError, ValueError):
        pass
    return []


def valid_sample(sample):
    return (
        isinstance(sample, dict)
        and sample.get("label") in LABELS
        and isinstance(sample.get("features"), list)
        and len(sample["features"]) == 784
        and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                and 0 <= v <= 1 for v in sample["features"])
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            return self.send_json({"ok": True, "learned": len(load_learned())})
        if self.path == "/api/learned":
            return self.send_json({"samples": load_learned()})
        path = self.path.split("?")[0]
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (FRONTEND / rel).resolve()
        if FRONTEND.resolve() not in target.parents or not target.is_file():
            return self.send_json({"error": "Not found."}, 404)
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type",
                         mimetypes.guess_type(target.name)[0] or "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/learn":
            return self.send_json({"error": "Not found."}, 404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > 200_000:
                raise ValueError("bad length")
            sample = json.loads(self.rfile.read(length))
        except (ValueError, TypeError):
            return self.send_json({"error": "Invalid request."}, 400)
        if not valid_sample(sample):
            return self.send_json(
                {"error": "Sample needs a valid label and 784 features."}, 400)
        clean = {"label": sample["label"],
                 "features": [round(float(v), 3) for v in sample["features"]]}
        with LOCK:
            samples = load_learned()
            samples.append(clean)
            DATA_DIR.mkdir(exist_ok=True)
            LEARNED_FILE.write_text(json.dumps(samples), encoding="utf-8")
        return self.send_json({"ok": True, "learned": len(samples)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Bilingual Digit Recognizer running at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
