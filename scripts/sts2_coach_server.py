"""Serve the offline coach on loopback. Neural inference always uses CPU."""
from __future__ import annotations

import argparse
import json
import re
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from sts2_coach.analyzer import CACHE, PROFILES, configure_cpu, json_bytes
from sts2_coach.live import LiveAdvisor

STATIC = ROOT / "src/sts2_coach/web"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/coach.css": ("coach.css", "text/css; charset=utf-8"),
    "/coach.js": ("coach.js", "text/javascript; charset=utf-8"),
}
REPLAY_PATH = re.compile(r"/api/replay/([a-z0-9][a-z0-9-]{0,63})")
SUMMARY = ("id", "seed", "character", "ascension", "win", "floor", "decisions", "model",
           "demos", "provenance")


class Replays:
    def __init__(self):
        self.payloads = {}
        self.summaries = []
        for path in sorted(CACHE.glob("*.json")):
            data = path.read_bytes()
            parsed = json.loads(data)
            if (parsed.get("schema") != 1 or parsed.get("id") != path.stem
                    or parsed.get("decisions") != len(parsed.get("steps", []))):
                raise ValueError(f"Invalid replay cache: {path.name}")
            self.payloads[path.stem] = data
            self.summaries.append({key: parsed[key] for key in SUMMARY})
        self.summaries.sort(key=lambda entry: (not entry["win"], entry["id"]))


class CoachServer(ThreadingHTTPServer):
    def __init__(self, port: int, observer: LiveAdvisor):
        self.observer = observer
        self.replays = Replays()
        super().__init__(("127.0.0.1", port), CoachHandler)


class CoachHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ASSETS:
            name, content_type = ASSETS[path]
            self.respond(200, (STATIC / name).read_bytes(), content_type)
        elif path == "/favicon.ico":
            self.respond(204, b"")
        elif path == "/api/replays":
            self.respond(200, json_bytes({"replays": self.server.replays.summaries}))
        elif match := REPLAY_PATH.fullmatch(path):
            data = self.server.replays.payloads.get(match[1])
            if data is None:
                self.respond(404, json_bytes({"error": "复盘不存在"}))
            else:
                self.respond(200, data)
        elif path in {"/api/live/status", "/api/live/advice"}:
            self.respond(200, json_bytes(self.server.observer.view(include_advice=path.endswith("advice"))))
        else:
            self.respond(404, json_bytes({"error": "页面不存在"}))

    def do_POST(self) -> None:
        self.respond(405, json_bytes({"error": "导师接口只读"}))

    def respond(self, status: int, data: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, fmt: str, *args) -> None:
        if not self.path.startswith("/api/live/"):
            super().log_message(fmt, *args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--device", choices=["cpu"], default="cpu")
    p.add_argument("--mcp-port", type=int, default=15526)
    p.add_argument("--game-version", choices=PROFILES, default="v0.114.0")
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.mcp_port <= 65535:
        p.error("ports must be between 1 and 65535")
    if args.port in {8765, args.mcp_port} or args.mcp_port in {8765, 8766}:
        p.error("use separate coach and STS2_MCP ports, outside the 8765 panel")
    configure_cpu()
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    observer = LiveAdvisor(args.mcp_port, args.game_version)
    with CoachServer(args.port, observer) as server:
        observer.start()
        try:
            print(f"STS2 AI 爬塔导师 · http://127.0.0.1:{args.port} · CPU", flush=True)
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            observer.close()


if __name__ == "__main__":
    main()
