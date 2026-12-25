"""
TicketPilot — Lightweight Local Web Demo Server
================================================
Serves a sleek, LinkedIn-ready web interface visualizing every step of the
LLM tool-calling loop in real time:
  User Query → Raw LLM Tool Call → Python Execution → Final Grounded Answer

Uses only Python's standard library (zero extra web dependencies).

Usage:
  python web_app.py              # Opens on http://127.0.0.1:8080
  python web_app.py --port 8000
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from agent import DEMO_SCENARIOS, get_provider_status, run_ticketpilot_turn
from tools import CUSTOMERS, ORDERS, TOOL_SCHEMAS

STATIC_DIR = Path(__file__).parent / "static"


class TicketPilotHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing the UI and JSON API endpoints."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console output clean and readable during demo recording
        print(f"[TicketPilot] {self.address_string()} - {format % args}")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        content_type, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type or 'text/html'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route in {"/", "/index.html"}:
            self._send_file(STATIC_DIR / "index.html")
            return
        if route == "/api/meta":
            self._send_json(
                {
                    "status": get_provider_status(),
                    "scenarios": DEMO_SCENARIOS,
                    "schemas": TOOL_SCHEMAS,
                    "orders": list(ORDERS.values()),
                    "customers": list(CUSTOMERS.values()),
                }
            )
            return
        self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route != "/api/chat":
            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        message = str(payload.get("message", "")).strip()
        if not message:
            self._send_json({"error": "Please enter a non-empty message."}, HTTPStatus.BAD_REQUEST)
            return

        requested_mock = bool(payload.get("mock", False))
        provider = payload.get("provider") or None
        status = get_provider_status()

        # If no key is configured and the user didn't force live mode, fail cleanly
        # unless mock mode is explicitly enabled by the client.
        use_mock = requested_mock or (payload.get("auto_preview", False) and not status["live_ready"])

        try:
            result = run_ticketpilot_turn(
                message,
                provider=provider,
                mock=use_mock,
            )
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the TicketPilot local web demo")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically")
    args = parser.parse_args(argv)

    status = get_provider_status()
    server = ThreadingHTTPServer((args.host, args.port), TicketPilotHandler)
    url = f"http://{args.host}:{args.port}"

    print("=" * 60)
    print(f"TicketPilot Web Demo running at {url}")
    if status["live_ready"]:
        print(f"Mode: LIVE API ({status['active_provider']} · {status['active_model']})")
    else:
        print("Mode: PREVIEW READY (No API key detected in .env yet —")
        print("      add GEMINI_API_KEY or GROQ_API_KEY for live LLM calls)")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down TicketPilot server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
