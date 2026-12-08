"""Serve the Blindspot web app locally.

Run:  python server.py              then open http://localhost:8000
      python server.py --port 8001

Blindspot runs entirely in the browser (face models via onnxruntime-web in a Web
Worker), so this is just a static file server. It exists for two headers:

- Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy make the page
  "cross-origin isolated", which lets onnxruntime use several threads. Without them it
  still works, on one thread. vercel.json sets the same headers in production.
- Cache-Control: no-cache, so an updated app.js is picked up on reload.

Standard library only: no install needed to run the web app.
"""

from __future__ import annotations

import argparse
import functools
import http.server
from pathlib import Path

WEB_DIR = Path(__file__).parent / "web"
HOST, DEFAULT_PORT = "127.0.0.1", 8000


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
    }

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        pass  # quiet: one line per request is noise


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Blindspot on localhost.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port on 127.0.0.1 (default 8000)")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    if not (WEB_DIR / "models" / "sface_2021dec_int8w.onnx").is_file():
        parser.error("web/models/ is missing its models; see web/models/README.md")

    handler = functools.partial(Handler, directory=str(WEB_DIR))
    with http.server.ThreadingHTTPServer((HOST, args.port), handler) as server:
        print(f"Blindspot running at http://localhost:{args.port}  (Ctrl-C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
