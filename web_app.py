"""
TicketPilot — Week 2 Support Ticket Triage Web Dashboard
=========================================================
Serves a clean SaaS helpdesk dashboard inspired by KL-Webmedia's
Smart Design System (dribbble.com/shots/15249109-FREE-UI-Widgets-Components).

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

from agent import (
    DEFAULT_MAX_STEPS,
    DEMO_SCENARIOS,
    SAFETY_CAP_TEST_TICKET,
    get_provider_status,
    load_tickets,
    run_batch_triage,
    run_safety_cap_verification,
    run_ticketpilot_turn,
    triage_ticket,
)
from tools import CUSTOMERS, ORDERS, TOOL_SCHEMAS, get_escalation_log

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
REPORTS_DIR = ROOT_DIR / "reports"
LATEST_REPORT_PATH = REPORTS_DIR / "latest_run.json"
BASELINE_REPORT_PATH = REPORTS_DIR / "baseline_run.json"


def _load_saved_report() -> dict[str, Any] | None:
    for path in (LATEST_REPORT_PATH, BASELINE_REPORT_PATH):
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return None


def _save_latest_report(data: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_REPORT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TicketPilotHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing the dashboard UI and JSON triage API."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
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

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            parsed = json.loads(body.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, HTTPStatus.BAD_REQUEST)
            return None

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route in {"/", "/index.html"}:
            self._send_file(STATIC_DIR / "index.html")
            return
        if route == "/api/meta":
            tickets = load_tickets()
            saved = _load_saved_report()
            self._send_json(
                {
                    "status": get_provider_status(),
                    "max_steps": DEFAULT_MAX_STEPS,
                    "scenarios": DEMO_SCENARIOS,
                    "schemas": TOOL_SCHEMAS,
                    "orders": list(ORDERS.values()),
                    "customers": list(CUSTOMERS.values()),
                    "tickets": tickets,
                    "safety_test_ticket": SAFETY_CAP_TEST_TICKET,
                    "escalation_log": get_escalation_log(),
                    "latest_batch": saved,
                }
            )
            return
        self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        payload = self._read_json_body()
        if payload is None:
            return

        status = get_provider_status()
        requested_mock = bool(payload.get("mock", False))
        use_mock = requested_mock or (bool(payload.get("auto_preview", False)) and not status["live_ready"])
        provider = payload.get("provider") or None
        max_steps = int(payload.get("max_steps", DEFAULT_MAX_STEPS))
        max_steps = max(1, min(max_steps, 10))

        try:
            if route == "/api/triage":
                ticket_id = payload.get("ticket_id")
                if ticket_id:
                    tickets = load_tickets()
                    match = next((t for t in tickets if t["id"].upper() == str(ticket_id).upper()), None)
                    if not match:
                        self._send_json({"error": f"Ticket '{ticket_id}' not found."}, HTTPStatus.NOT_FOUND)
                        return
                    result = triage_ticket(match, provider=provider, max_steps=max_steps, mock=use_mock)
                    self._send_json(result)
                    return

                ticket_obj = payload.get("ticket")
                if isinstance(ticket_obj, dict):
                    result = triage_ticket(ticket_obj, provider=provider, max_steps=max_steps, mock=use_mock)
                    self._send_json(result)
                    return

                message = str(payload.get("message", "")).strip()
                if not message:
                    self._send_json({"error": "Provide ticket_id, ticket, or non-empty message."}, HTTPStatus.BAD_REQUEST)
                    return
                result = run_ticketpilot_turn(message, provider=provider, max_steps=max_steps, mock=use_mock)
                self._send_json(result)
                return

            if route == "/api/batch":
                tickets = load_tickets()
                batch = run_batch_triage(tickets, provider=provider, max_steps=max_steps, mock=use_mock)
                if not use_mock:
                    _save_latest_report(batch)
                self._send_json(batch)
                return

            if route == "/api/safety-test":
                check = run_safety_cap_verification(max_steps=max_steps, provider=provider, mock=use_mock)
                self._send_json(check)
                return

            if route == "/api/chat":
                message = str(payload.get("message", "")).strip()
                if not message:
                    self._send_json({"error": "Please enter a non-empty message."}, HTTPStatus.BAD_REQUEST)
                    return
                result = run_ticketpilot_turn(message, provider=provider, max_steps=max_steps, mock=use_mock)
                self._send_json(result)
                return

            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the TicketPilot Week 2 web dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab automatically")
    args = parser.parse_args(argv)

    status = get_provider_status()
    server = ThreadingHTTPServer((args.host, args.port), TicketPilotHandler)
    url = f"http://{args.host}:{args.port}"

    print("=" * 64)
    print(f"TicketPilot Week 2 Dashboard running at {url}")
    if status["live_ready"]:
        print(f"Mode: LIVE API ({status['active_provider']} · {status['active_model']})")
    else:
        print("Mode: PREVIEW READY (Add GEMINI_API_KEY or GROQ_API_KEY to .env for live runs)")
    print(f"Safety Cap: {DEFAULT_MAX_STEPS} tool-call rounds")
    print("Press Ctrl+C to stop.")
    print("=" * 64)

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
