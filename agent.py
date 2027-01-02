"""
TicketPilot — Multi-Tool Support Ticket Triage Agent (Week 2)
=============================================================
Upgrades Week 1's single lookup loop into a multi-round autonomous triage agent:
  1. Reads a structured support ticket (id, subject, body, customer_email, order_id)
  2. Uses an explicit system prompt defining role, toolset, and boundaries
  3. Runs a multi-round tool-calling loop until the LLM returns a final message
     (or hits the safety cap — default 5 tool-call rounds — with a logged warning)
  4. Logs every tool call with its arguments and returned result
  5. Outputs a structured triage record: category, tools called, escalation flag,
     drafted customer reply, and full step-by-step execution trace

Supports BOTH free-tier providers:
  - Google Gemini API (`google-genai` SDK) — default
  - Groq API (`groq` SDK)

Usage:
  python agent.py --batch                  # Triage all tickets in tickets.json
  python agent.py --batch --save-report    # Save JSON report to reports/
  python agent.py --safety-test            # Verify runaway-loop safety cap
  python agent.py --demo                   # Run 3 showcase scenarios
  python agent.py --ticket TKT-004         # Triage a single ticket by ID
  python agent.py "Status of order A123?"  # Free-form single query
  python agent.py --mock --batch           # Offline preview (clearly labeled)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.json import JSON
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from tools import (
    TOOL_SCHEMAS,
    execute_tool,
    get_escalation_log,
    get_gemini_function_declarations,
    get_groq_tools,
    reset_escalation_log,
)

# Load variables from .env (never commit .env!)
load_dotenv()

console = Console()
logger = logging.getLogger("ticketpilot")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

ROOT_DIR = Path(__file__).resolve().parent
TICKETS_PATH = ROOT_DIR / "tickets.json"
DEFAULT_MAX_STEPS = 5

VALID_CATEGORIES = ("billing", "shipping", "bug", "other")

# Tuned Week 2 triage system prompt (v2 — refined after reviewing baseline_run.json)
# Fixes observed in baseline:
#   - TKT-002, TKT-003, TKT-007 mislabeled as "shipping" instead of "billing"
#   - TKT-003 falsely claimed a cancellation/refund had already been executed
#   - TKT-012 called lookup_order_status unnecessarily on a pure browser bug
SYSTEM_PROMPT = (
    "You are TicketPilot, a careful and friendly customer support triage agent.\n"
    "Your job is to read each incoming support ticket, gather all needed context using "
    "the provided tools, and then produce a final triage result with a suggested category "
    "and a short, empathetic customer reply.\n\n"
    "Available tools (read-only checks + human escalation):\n"
    "- classify_ticket_category(text): Keyword-based category helper (billing, shipping, bug, other).\n"
    "- lookup_order_status(order_id): Shipping status, carrier, tracking, ETA, and item details.\n"
    "- lookup_customer(email): Customer tier, open tickets, preferred contact, and order IDs.\n"
    "- check_refund_eligibility(order_id): Refund policy check (30-day window, already refunded, final sale).\n"
    "- escalate_to_human(reason, ticket_id, priority): Hand off risky, complex, or low-confidence cases.\n\n"
    "Category rubric (pick the SINGLE best category for the customer's main request):\n"
    "- billing: Refunds, returns for a refund, order cancellations before shipment, duplicate charges, "
    "chargebacks, invoices, or payment issues — even if the ticket mentions an order ID or delivery.\n"
    "- shipping: Tracking, ETA, delayed/lost/in-transit delivery questions where the main ask is "
    "where the package is or when it will arrive.\n"
    "- bug: Website/app crashes, 500 errors, frozen buttons, login issues — even if triggered while "
    "viewing an invoice or checking out.\n"
    "- other: Partnerships, sponsorships, general questions unrelated to orders, billing, or bugs.\n\n"
    "Workflow rules:\n"
    "1. Call classify_ticket_category on the ticket subject and body first.\n"
    "2. If an order ID is mentioned, call lookup_order_status. Only call lookup_customer + "
    "lookup_order_status without an order ID when the customer asks about their orders or account "
    "status (do NOT look up unrelated past orders for pure website/app bug reports).\n"
    "3. Always check BOTH order status and refund eligibility before replying about a refund, return, "
    "cancellation, or duplicate charge tied to an order.\n"
    "4. Call escalate_to_human for chargeback/legal threats, damaged final-sale items, critical bugs "
    "blocking Enterprise accounts, or cases where you are not confident resolving automatically.\n"
    "5. Never invent tracking numbers, ETAs, order items, or refund promises. Because your lookup tools "
    "are read-only, NEVER claim you already processed/issued a refund or cancelled an order — instead "
    "state whether it is eligible and explain that our team will process it (or how to proceed).\n"
    "6. If a tool returns 'not found', honestly report that the record could not be found.\n"
    "7. When you have gathered all necessary context, respond ONLY with a JSON object:\n"
    '   {"category": "billing|shipping|bug|other", "summary": "1-sentence internal summary", '
    '"reply": "short, helpful customer reply (2-4 sentences)"}'
)

# Deliberately confusing ticket used to verify the safety cap stops runaway loops
SAFETY_CAP_TEST_TICKET: dict[str, Any] = {
    "id": "TKT-LOOP",
    "subject": "Endless cross-check test ticket",
    "body": (
        "Please keep verifying everything repeatedly: look up priya.sharma@example.com, "
        "then check A123, then check D204, then re-verify refund eligibility for A123 and D204, "
        "then classify again, then look up Z999, then check refund for Z999, and never stop "
        "checking until you are 1000% certain every single tool agrees."
    ),
    "customer_email": "priya.sharma@example.com",
    "order_id": "A123",
    "expected_category": "shipping",
}

DEMO_SCENARIOS = [
    {
        "id": "known-order",
        "title": "Shipping Lookup (Single Order)",
        "badge": "Order A123",
        "query": "What's the status of order A123?",
    },
    {
        "id": "refund-multi-tool",
        "title": "Refund + Status Check",
        "badge": "Multi-Tool",
        "query": (
            "Order B456 arrived, but the switches feel too heavy. "
            "Can you check the order status and tell me if I'm eligible for a refund?"
        ),
    },
    {
        "id": "chargeback-escalation",
        "title": "Duplicate Charge + Escalation",
        "badge": "Escalate",
        "query": (
            "I was charged twice on order A123! If this isn't refunded immediately "
            "I'm filing a chargeback tomorrow."
        ),
    },
]

PLACEHOLDER_VALUES = {
    "",
    "your_gemini_api_key_here",
    "your_groq_api_key_here",
    "YOUR_API_KEY",
}


# ---------------------------------------------------------------------------
# Data & formatting helpers
# ---------------------------------------------------------------------------
def load_tickets(path: Path | str = TICKETS_PATH) -> list[dict[str, Any]]:
    """Load support tickets from tickets.json."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Tickets file not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("tickets.json must contain a JSON array of ticket objects.")
    return data


def format_ticket_prompt(ticket: dict[str, Any]) -> str:
    """Format a structured ticket dict into a clean user prompt for the agent."""
    lines = [
        f"Ticket ID: {ticket.get('id', 'ADHOC')}",
        f"Customer Email: {ticket.get('customer_email') or 'Not provided'}",
        f"Order ID: {ticket.get('order_id') or 'Not provided'}",
        f"Subject: {ticket.get('subject', '').strip()}",
        f"Body: {ticket.get('body', '').strip()}",
    ]
    return "\n".join(lines)


def _extract_triage_output(raw_text: str, tool_calls: list[dict[str, Any]]) -> dict[str, str]:
    """Parse structured JSON {category, summary, reply} from the LLM's final message."""
    text = (raw_text or "").strip()
    candidate: dict[str, Any] | None = None

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    json_str = fence_match.group(1) if fence_match else None
    if not json_str:
        brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace_match:
            json_str = brace_match.group(0)

    if json_str:
        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, dict):
                candidate = parsed
        except json.JSONDecodeError:
            candidate = None

    # Fallback category from classify_ticket_category tool call
    classifier_category = "other"
    for call in tool_calls:
        if call.get("name") == "classify_ticket_category":
            cat = str(call.get("result", {}).get("category", "other")).lower()
            if cat in VALID_CATEGORIES:
                classifier_category = cat
                break

    if candidate:
        cat = str(candidate.get("category", classifier_category)).strip().lower()
        if cat not in VALID_CATEGORIES:
            cat = classifier_category
        return {
            "category": cat,
            "summary": str(candidate.get("summary", "")).strip(),
            "reply": str(candidate.get("reply", text)).strip(),
        }

    return {
        "category": classifier_category,
        "summary": "",
        "reply": text,
    }


def _collect_trace_stats(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize tools called, round count, and escalations from loop steps."""
    all_calls: list[dict[str, Any]] = []
    tool_rounds = 0
    for step in steps:
        if step.get("type") == "tool_call":
            tool_rounds += 1
            all_calls.extend(step.get("calls", []))

    tools_called = [c["name"] for c in all_calls]
    unique_tools = list(dict.fromkeys(tools_called))
    escalation_call = next(
        (c for c in all_calls if c.get("name") == "escalate_to_human"),
        None,
    )
    escalation_result = escalation_call.get("result", {}) if escalation_call else {}
    return {
        "all_calls": all_calls,
        "tools_called": tools_called,
        "unique_tools": unique_tools,
        "tool_rounds": tool_rounds,
        "escalated": escalation_call is not None,
        "escalation_reason": escalation_result.get("reason") if escalation_call else None,
        "escalation_priority": escalation_result.get("priority") if escalation_call else None,
        "escalation_id": escalation_result.get("escalation_id") if escalation_call else None,
    }


# ---------------------------------------------------------------------------
# Provider & configuration helpers
# ---------------------------------------------------------------------------
def _is_real_key(value: str | None) -> bool:
    return bool(value and value.strip() not in PLACEHOLDER_VALUES)


def detect_provider(preferred: str | None = None) -> tuple[str, str]:
    """Return (provider_name, model_name) based on env vars or CLI flag."""
    provider = (preferred or os.getenv("LLM_PROVIDER") or "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    if not provider:
        if _is_real_key(gemini_key):
            provider = "gemini"
        elif _is_real_key(groq_key):
            provider = "groq"
        else:
            provider = "gemini"

    if provider == "gemini":
        return "gemini", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if provider == "groq":
        return "groq", os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Use 'gemini' or 'groq'.")


def get_provider_status() -> dict[str, Any]:
    """Report which API keys are configured (boolean only — never leaks keys)."""
    gemini_ready = _is_real_key(os.getenv("GEMINI_API_KEY"))
    groq_ready = _is_real_key(os.getenv("GROQ_API_KEY"))
    provider, model = detect_provider()
    return {
        "active_provider": provider,
        "active_model": model,
        "gemini_configured": gemini_ready,
        "groq_configured": groq_ready,
        "live_ready": (provider == "gemini" and gemini_ready) or (provider == "groq" and groq_ready),
        "max_steps": DEFAULT_MAX_STEPS,
    }


def _safe_dump(obj: Any) -> Any:
    """Convert SDK response objects into JSON-serializable Python dicts."""
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json", exclude_none=True)
        except TypeError:
            return obj.model_dump(exclude_none=True)
    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
        return obj
    return {"repr": repr(obj)}


def _log_tool_call(step_num: int, name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
    """Log every tool call with its arguments and result."""
    logger.info(
        "Round %d tool call: %s(%s) -> %s",
        step_num,
        name,
        json.dumps(args, ensure_ascii=False),
        json.dumps(result, ensure_ascii=False),
    )


def _build_loop_result(
    *,
    provider: str,
    model: str,
    mode: str,
    user_message: str,
    steps: list[dict[str, Any]],
    final_raw_text: str,
    total_latency_ms: int,
    max_steps: int,
    hit_safety_cap: bool,
    ticket_id: str | None = None,
    subject: str | None = None,
    customer_email: str | None = None,
    order_id: str | None = None,
    expected_category: str | None = None,
) -> dict[str, Any]:
    stats = _collect_trace_stats(steps)
    parsed = _extract_triage_output(final_raw_text, stats["all_calls"])
    warning_msg: str | None = None
    if hit_safety_cap:
        warning_msg = (
            f"Safety cap reached after {max_steps} tool-call rounds without a final "
            "non-tool-call message. Stopping loop to prevent infinite execution."
        )
        logger.warning("[%s] %s", ticket_id or "ADHOC", warning_msg)

    return {
        "ticket_id": ticket_id,
        "subject": subject,
        "customer_email": customer_email,
        "order_id": order_id,
        "expected_category": expected_category,
        "provider": provider,
        "model": model,
        "mode": mode,
        "user_message": user_message,
        "category": parsed["category"],
        "summary": parsed["summary"],
        "draft_reply": parsed["reply"],
        "final_answer": parsed["reply"],
        "tools_called": stats["tools_called"],
        "unique_tools": stats["unique_tools"],
        "tool_rounds": stats["tool_rounds"],
        "max_steps": max_steps,
        "hit_safety_cap": hit_safety_cap,
        "warning": warning_msg,
        "escalated": stats["escalated"],
        "escalation_id": stats["escalation_id"],
        "escalation_reason": stats["escalation_reason"],
        "escalation_priority": stats["escalation_priority"],
        "steps": steps,
        "total_latency_ms": total_latency_ms,
    }


# ---------------------------------------------------------------------------
# Manual multi-round tool-calling loop: Google Gemini (google-genai SDK)
# ---------------------------------------------------------------------------
def _call_gemini_with_retry(client: Any, *, model: str, contents: list[Any], config: Any, max_retries: int = 4) -> Any:
    """Invoke Gemini generate_content with automatic retry on Free-Tier 429 rate limits."""
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            err_text = str(exc)
            is_rate_limit = "429" in err_text or "RESOURCE_EXHAUSTED" in err_text
            if not is_rate_limit or attempt >= max_retries:
                raise
            delay_match = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", err_text, flags=re.IGNORECASE)
            wait_s = float(delay_match.group(1)) + 2.0 if delay_match else min(60.0, 15.0 * (attempt + 1))
            logger.warning(
                "Rate limit hit (429 Free Tier). Sleeping %.1fs before retry %d/%d...",
                wait_s,
                attempt + 1,
                max_retries,
            )
            time.sleep(wait_s)


def _run_gemini_loop(
    user_message: str,
    model: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    ticket_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not _is_real_key(api_key):
        raise RuntimeError(
            "GEMINI_API_KEY is not set in your .env file. "
            "Copy .env.example to .env and add your free key from https://aistudio.google.com/apikey"
        )

    from google import genai
    from google.genai import types

    meta = ticket_meta or {}
    client = genai.Client(api_key=api_key)
    tool = types.Tool(function_declarations=get_gemini_function_declarations())
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[tool],
        temperature=0.0,
    )

    contents: list[Any] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    ]

    steps: list[dict[str, Any]] = []
    overall_start = time.perf_counter()

    for round_num in range(1, max_steps + 1):
        step_start = time.perf_counter()
        response = _call_gemini_with_retry(
            client,
            model=model,
            contents=contents,
            config=config,
        )
        latency_ms = round((time.perf_counter() - step_start) * 1000)

        raw_payload = _safe_dump(response)
        function_calls = list(getattr(response, "function_calls", None) or [])

        if function_calls:
            if getattr(response, "candidates", None):
                contents.append(response.candidates[0].content)

            call_records = []
            response_parts = []
            for fc in function_calls:
                fc_name = fc.name
                fc_args = dict(fc.args) if fc.args is not None else {}
                fc_id = getattr(fc, "id", None)

                result = execute_tool(fc_name, fc_args)
                _log_tool_call(round_num, fc_name, fc_args, result)

                call_records.append(
                    {
                        "id": fc_id,
                        "name": fc_name,
                        "arguments": fc_args,
                        "result": result,
                    }
                )

                part_kwargs: dict[str, Any] = {
                    "name": fc_name,
                    "response": result,
                }
                if fc_id:
                    part_kwargs["id"] = fc_id
                response_parts.append(types.Part.from_function_response(**part_kwargs))

            contents.append(types.Content(role="user", parts=response_parts))
            steps.append(
                {
                    "step": round_num,
                    "type": "tool_call",
                    "latency_ms": latency_ms,
                    "raw_response": raw_payload,
                    "calls": call_records,
                }
            )
            continue

        final_text = (getattr(response, "text", None) or "").strip()
        steps.append(
            {
                "step": round_num,
                "type": "final_answer",
                "latency_ms": latency_ms,
                "raw_response": raw_payload,
                "text": final_text,
            }
        )
        return _build_loop_result(
            provider="gemini",
            model=model,
            mode="live",
            user_message=user_message,
            steps=steps,
            final_raw_text=final_text,
            total_latency_ms=round((time.perf_counter() - overall_start) * 1000),
            max_steps=max_steps,
            hit_safety_cap=False,
            ticket_id=meta.get("id"),
            subject=meta.get("subject"),
            customer_email=meta.get("customer_email"),
            order_id=meta.get("order_id"),
            expected_category=meta.get("expected_category"),
        )

    return _build_loop_result(
        provider="gemini",
        model=model,
        mode="live",
        user_message=user_message,
        steps=steps,
        final_raw_text=(
            f"Stopped after reaching the safety cap ({max_steps} tool-call rounds). "
            "Flagging this ticket for human review."
        ),
        total_latency_ms=round((time.perf_counter() - overall_start) * 1000),
        max_steps=max_steps,
        hit_safety_cap=True,
        ticket_id=meta.get("id"),
        subject=meta.get("subject"),
        customer_email=meta.get("customer_email"),
        order_id=meta.get("order_id"),
        expected_category=meta.get("expected_category"),
    )


# ---------------------------------------------------------------------------
# Manual multi-round tool-calling loop: Groq (OpenAI-compatible schema)
# ---------------------------------------------------------------------------
def _run_groq_loop(
    user_message: str,
    model: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    ticket_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY")
    if not _is_real_key(api_key):
        raise RuntimeError(
            "GROQ_API_KEY is not set in your .env file. "
            "Copy .env.example to .env and add your free key from https://console.groq.com/keys"
        )

    from groq import Groq

    meta = ticket_meta or {}
    client = Groq(api_key=api_key)
    tools = get_groq_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    steps: list[dict[str, Any]] = []
    overall_start = time.perf_counter()

    for round_num in range(1, max_steps + 1):
        step_start = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.0,
        )
        latency_ms = round((time.perf_counter() - step_start) * 1000)

        raw_payload = _safe_dump(response)
        message = response.choices[0].message
        tool_calls = list(getattr(message, "tool_calls", None) or [])

        if tool_calls:
            messages.append(_safe_dump(message))

            call_records = []
            for tc in tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                result = execute_tool(fn_name, fn_args)
                _log_tool_call(round_num, fn_name, fn_args, result)

                call_records.append(
                    {
                        "id": tc.id,
                        "name": fn_name,
                        "arguments": fn_args,
                        "result": result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": json.dumps(result),
                    }
                )

            steps.append(
                {
                    "step": round_num,
                    "type": "tool_call",
                    "latency_ms": latency_ms,
                    "raw_response": raw_payload,
                    "calls": call_records,
                }
            )
            continue

        final_text = (getattr(message, "content", None) or "").strip()
        steps.append(
            {
                "step": round_num,
                "type": "final_answer",
                "latency_ms": latency_ms,
                "raw_response": raw_payload,
                "text": final_text,
            }
        )
        return _build_loop_result(
            provider="groq",
            model=model,
            mode="live",
            user_message=user_message,
            steps=steps,
            final_raw_text=final_text,
            total_latency_ms=round((time.perf_counter() - overall_start) * 1000),
            max_steps=max_steps,
            hit_safety_cap=False,
            ticket_id=meta.get("id"),
            subject=meta.get("subject"),
            customer_email=meta.get("customer_email"),
            order_id=meta.get("order_id"),
            expected_category=meta.get("expected_category"),
        )

    return _build_loop_result(
        provider="groq",
        model=model,
        mode="live",
        user_message=user_message,
        steps=steps,
        final_raw_text=(
            f"Stopped after reaching the safety cap ({max_steps} tool-call rounds). "
            "Flagging this ticket for human review."
        ),
        total_latency_ms=round((time.perf_counter() - overall_start) * 1000),
        max_steps=max_steps,
        hit_safety_cap=True,
        ticket_id=meta.get("id"),
        subject=meta.get("subject"),
        customer_email=meta.get("customer_email"),
        order_id=meta.get("order_id"),
        expected_category=meta.get("expected_category"),
    )


# ---------------------------------------------------------------------------
# Explicit offline preview mode (simulated LLM decisions, REAL Python tools)
# ---------------------------------------------------------------------------
def _make_preview_step(step_num: int, calls: list[dict[str, Any]], note: str) -> dict[str, Any]:
    return {
        "step": step_num,
        "type": "tool_call",
        "latency_ms": 10 + step_num * 3,
        "raw_response": {
            "note": note,
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"function_call": {"name": c["name"], "args": c["arguments"]}}
                            for c in calls
                        ],
                    }
                }
            ],
        },
        "calls": calls,
    }


def _run_mock_loop(
    user_message: str,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    ticket_meta: dict[str, Any] | None = None,
    force_loop: bool = False,
) -> dict[str, Any]:
    """
    Simulate the LLM's multi-round tool decisions locally while executing
    the REAL Python tool functions in tools.py. Always marked mode='preview'.
    """
    overall_start = time.perf_counter()
    meta = ticket_meta or {}
    steps: list[dict[str, Any]] = []
    lower_msg = user_message.lower()

    if force_loop:
        for r in range(1, max_steps + 1):
            args = {"text": user_message}
            res = execute_tool("classify_ticket_category", args)
            _log_tool_call(r, "classify_ticket_category", args, res)
            call_rec = {
                "id": f"loop-call-{r}",
                "name": "classify_ticket_category",
                "arguments": args,
                "result": res,
            }
            steps.append(
                _make_preview_step(
                    r,
                    [call_rec],
                    f"SAFETY CAP TEST — Simulated confused model repeating tool call (round {r}/{max_steps})",
                )
            )
        return _build_loop_result(
            provider="preview",
            model="offline-simulator",
            mode="preview",
            user_message=user_message,
            steps=steps,
            final_raw_text=(
                f"Stopped after reaching the safety cap ({max_steps} tool-call rounds). "
                "Flagging this ticket for human review."
            ),
            total_latency_ms=round((time.perf_counter() - overall_start) * 1000),
            max_steps=max_steps,
            hit_safety_cap=True,
            ticket_id=meta.get("id"),
            subject=meta.get("subject"),
            customer_email=meta.get("customer_email"),
            order_id=meta.get("order_id"),
            expected_category=meta.get("expected_category"),
        )

    step_num = 1
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", user_message)
    order_matches = list(dict.fromkeys(m.upper() for m in re.findall(r"\b([A-Za-z]\d{3})\b", user_message)))
    mentions_refund = any(kw in lower_msg for kw in ("refund", "return", "cancel", "charged twice", "duplicate charge", "chargeback"))
    mentions_escalation = any(kw in lower_msg for kw in ("chargeback", "publicly", "lawsuit", "smudged", "damaged", "final sale"))

    # Round 1: classify ticket
    classify_text = f"{meta.get('subject', '')} {meta.get('body', user_message)}".strip()
    cls_args = {"text": classify_text}
    cls_res = execute_tool("classify_ticket_category", cls_args)
    _log_tool_call(step_num, "classify_ticket_category", cls_args, cls_res)
    steps.append(
        _make_preview_step(
            step_num,
            [{"id": f"prev-{step_num}-1", "name": "classify_ticket_category", "arguments": cls_args, "result": cls_res}],
            "PREVIEW MODE — Round 1: Classify incoming ticket",
        )
    )
    step_num += 1

    # Round 2: gather customer/order context
    order_results: list[dict[str, Any]] = []
    customer_result: dict[str, Any] | None = None
    refund_results: list[dict[str, Any]] = []

    if step_num <= max_steps and email_match and not order_matches:
        email = email_match.group(0)
        c_args = {"email": email}
        customer_result = execute_tool("lookup_customer", c_args)
        _log_tool_call(step_num, "lookup_customer", c_args, customer_result)
        steps.append(
            _make_preview_step(
                step_num,
                [{"id": f"prev-{step_num}-1", "name": "lookup_customer", "arguments": c_args, "result": customer_result}],
                "PREVIEW MODE — Round 2: Lookup customer profile",
            )
        )
        step_num += 1
        if customer_result.get("found"):
            order_matches = list(customer_result.get("order_ids", []))

    if step_num <= max_steps and order_matches:
        round_calls = []
        for idx, oid in enumerate(order_matches, start=1):
            o_args = {"order_id": oid}
            res = execute_tool("lookup_order_status", o_args)
            _log_tool_call(step_num, "lookup_order_status", o_args, res)
            order_results.append(res)
            round_calls.append({"id": f"prev-{step_num}-o{idx}", "name": "lookup_order_status", "arguments": o_args, "result": res})
            if mentions_refund:
                r_args = {"order_id": oid}
                r_res = execute_tool("check_refund_eligibility", r_args)
                _log_tool_call(step_num, "check_refund_eligibility", r_args, r_res)
                refund_results.append(r_res)
                round_calls.append({"id": f"prev-{step_num}-r{idx}", "name": "check_refund_eligibility", "arguments": r_args, "result": r_res})
        steps.append(_make_preview_step(step_num, round_calls, "PREVIEW MODE — Gather order & refund context"))
        step_num += 1

    # Round 3: optional human escalation
    esc_result: dict[str, Any] | None = None
    if step_num <= max_steps and mentions_escalation:
        priority = "urgent" if "chargeback" in lower_msg else "high"
        reason = "Chargeback/duplicate charge threat requires immediate human billing review." if "chargeback" in lower_msg else "Final-sale item arrived damaged/misprinted; requires human approval."
        e_args = {"reason": reason, "ticket_id": meta.get("id") or "ADHOC", "priority": priority}
        esc_result = execute_tool("escalate_to_human", e_args)
        _log_tool_call(step_num, "escalate_to_human", e_args, esc_result)
        steps.append(
            _make_preview_step(
                step_num,
                [{"id": f"prev-{step_num}-1", "name": "escalate_to_human", "arguments": e_args, "result": esc_result}],
                "PREVIEW MODE — Escalate high-risk ticket to human queue",
            )
        )
        step_num += 1

    category = cls_res.get("category", "other")
    if "crash" in lower_msg or "500" in lower_msg or "freeze" in lower_msg:
        category = "bug"
    elif "partner" in lower_msg or "workshop" in lower_msg:
        category = "other"

    reply_parts = []
    if order_results:
        for o in order_results:
            if o.get("found"):
                track = f" via {o['carrier']} ({o['tracking_number']})" if o.get("tracking_number") else ""
                eta = f" ETA: {o['eta']}." if o.get("eta") else ""
                reply_parts.append(f"Order {o['order_id']} ({o['item']}) is currently {o['status']}{track}.{eta}")
            else:
                reply_parts.append(f"I couldn't find order {o['order_id']} in our system — please double-check the ID.")
    if refund_results:
        for r in refund_results:
            if r.get("found"):
                reply_parts.append(f"Refund check for {r['order_id']}: {r['reason']}")
            else:
                reply_parts.append(r["reason"])
    if esc_result:
        reply_parts.append(f"I've escalated this ticket ({esc_result['escalation_id']}) to our specialist team for priority review.")
    if not reply_parts:
        reply_parts.append(
            f"Thanks for reaching out! I've routed your {category} request to the right team and we'll follow up shortly."
        )

    final_payload = json.dumps(
        {
            "category": category,
            "summary": f"Preview triage for {meta.get('id') or 'ad-hoc query'} ({category}).",
            "reply": " ".join(reply_parts),
        }
    )
    steps.append(
        {
            "step": step_num,
            "type": "final_answer",
            "latency_ms": 8,
            "raw_response": {"note": "PREVIEW MODE — Simulated final JSON triage output", "text": final_payload},
            "text": final_payload,
        }
    )
    return _build_loop_result(
        provider="preview",
        model="offline-simulator",
        mode="preview",
        user_message=user_message,
        steps=steps,
        final_raw_text=final_payload,
        total_latency_ms=round((time.perf_counter() - overall_start) * 1000),
        max_steps=max_steps,
        hit_safety_cap=False,
        ticket_id=meta.get("id"),
        subject=meta.get("subject"),
        customer_email=meta.get("customer_email"),
        order_id=meta.get("order_id"),
        expected_category=meta.get("expected_category"),
    )


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------
def run_ticketpilot_turn(
    user_message: str,
    *,
    provider: str | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    mock: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
    ticket_meta: dict[str, Any] | None = None,
    force_loop: bool = False,
) -> dict[str, Any]:
    """Run one user query or formatted ticket through the multi-round loop."""
    if mock or force_loop:
        return _run_mock_loop(
            user_message,
            max_steps=max_steps,
            ticket_meta=ticket_meta,
            force_loop=force_loop,
        )

    chosen_provider, model = detect_provider(provider)
    if chosen_provider == "gemini":
        return _run_gemini_loop(
            user_message,
            model=model,
            max_steps=max_steps,
            system_prompt=system_prompt,
            ticket_meta=ticket_meta,
        )
    return _run_groq_loop(
        user_message,
        model=model,
        max_steps=max_steps,
        system_prompt=system_prompt,
        ticket_meta=ticket_meta,
    )


def triage_ticket(
    ticket: dict[str, Any],
    *,
    provider: str | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    mock: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Triage a structured ticket dict from tickets.json."""
    prompt = format_ticket_prompt(ticket)
    return run_ticketpilot_turn(
        prompt,
        provider=provider,
        max_steps=max_steps,
        mock=mock,
        system_prompt=system_prompt,
        ticket_meta=ticket,
    )


def run_batch_triage(
    tickets: list[dict[str, Any]] | None = None,
    *,
    provider: str | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    mock: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Run the triage agent across all tickets and return aggregated stats."""
    ticket_list = tickets if tickets is not None else load_tickets()
    reset_escalation_log()
    results: list[dict[str, Any]] = []

    for idx, ticket in enumerate(ticket_list):
        if idx > 0 and not mock:
            time.sleep(0.5)
        res = triage_ticket(
            ticket,
            provider=provider,
            max_steps=max_steps,
            mock=mock,
            system_prompt=system_prompt,
        )
        results.append(res)

    category_counts: dict[str, int] = {c: 0 for c in VALID_CATEGORIES}
    multi_tool_count = 0
    escalation_count = 0
    safety_cap_hits = 0
    matches_expected = 0
    with_expected = 0

    for r in results:
        cat = r.get("category", "other")
        category_counts[cat] = category_counts.get(cat, 0) + 1
        if len(r.get("unique_tools", [])) >= 2:
            multi_tool_count += 1
        if r.get("escalated"):
            escalation_count += 1
        if r.get("hit_safety_cap"):
            safety_cap_hits += 1
        if r.get("expected_category"):
            with_expected += 1
            if r["category"] == r["expected_category"]:
                matches_expected += 1

    return {
        "total_tickets": len(results),
        "category_counts": category_counts,
        "multi_tool_tickets": multi_tool_count,
        "escalations": escalation_count,
        "escalation_rate": round(escalation_count / len(results), 2) if results else 0.0,
        "safety_cap_hits": safety_cap_hits,
        "accuracy_vs_expected": (
            f"{matches_expected}/{with_expected}" if with_expected else "N/A"
        ),
        "escalation_log": get_escalation_log(),
        "results": results,
    }


def run_safety_cap_verification(
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    provider: str | None = None,
    mock: bool = False,
) -> dict[str, Any]:
    """
    Verify the loop safety cap using:
      1. A deliberately confusing ticket run against the configured LLM (or preview)
      2. A deterministic forced-loop probe confirming the cap ALWAYS halts at max_steps
    """
    confusing_result = triage_ticket(
        SAFETY_CAP_TEST_TICKET,
        provider=provider,
        max_steps=max_steps,
        mock=mock,
    )
    forced_result = run_ticketpilot_turn(
        format_ticket_prompt(SAFETY_CAP_TEST_TICKET),
        max_steps=max_steps,
        ticket_meta=SAFETY_CAP_TEST_TICKET,
        force_loop=True,
    )
    return {
        "max_steps": max_steps,
        "confusing_ticket_run": confusing_result,
        "forced_loop_probe": forced_result,
        "cap_verified": bool(forced_result["hit_safety_cap"] and forced_result["tool_rounds"] == max_steps),
    }


# ---------------------------------------------------------------------------
# Pretty terminal rendering
# ---------------------------------------------------------------------------
def _compact_raw_tool_view(raw_response: dict[str, Any], provider: str) -> dict[str, Any]:
    if provider == "gemini":
        candidates = raw_response.get("candidates")
        if candidates:
            return {"candidates": candidates}
    if provider == "groq":
        choices = raw_response.get("choices")
        if choices:
            return {
                "id": raw_response.get("id"),
                "model": raw_response.get("model"),
                "choices": choices,
            }
    return raw_response


def render_banner() -> None:
    banner = Text()
    banner.append("TicketPilot", style="bold cyan")
    banner.append("  ·  Multi-Tool Support Ticket Triage Agent  ", style="bold white")
    banner.append("(Week 2)\n", style="dim")
    banner.append("Tools registered: ", style="dim")
    banner.append(", ".join(schema["name"] for schema in TOOL_SCHEMAS), style="green")
    banner.append(f"  |  Safety cap: {DEFAULT_MAX_STEPS} rounds", style="dim")
    console.print(Panel(banner, border_style="cyan", padding=(0, 2)))


def render_result(result: dict[str, Any], *, full_raw: bool = False) -> None:
    mode_tag = (
        "[bold green]LIVE API[/bold green]"
        if result["mode"] == "live"
        else "[bold yellow]PREVIEW / SIMULATED LLM[/bold yellow]"
    )
    header_title = (
        f"{result['ticket_id'] or 'Query'}  ·  {mode_tag}  ·  "
        f"{result['provider']} ({result['model']})"
    )
    console.print(
        Panel(
            f"[bold]{result['user_message']}[/bold]",
            title=header_title,
            border_style="blue",
        )
    )

    for step in result["steps"]:
        if step["type"] == "tool_call":
            raw_to_show = (
                step["raw_response"]
                if full_raw
                else _compact_raw_tool_view(step["raw_response"], result["provider"])
            )
            console.print(
                Panel(
                    JSON.from_data(raw_to_show),
                    title=f"[yellow]Round {step['step']}/{result['max_steps']} · LLM Tool Call · {step['latency_ms']} ms[/yellow]",
                    border_style="yellow",
                )
            )
            for call in step["calls"]:
                table = Table(show_header=False, box=None, padding=(0, 1))
                table.add_column("Field", style="bold magenta", width=10)
                table.add_column("Value")
                table.add_row("Call", f"[bold]{call['name']}[/bold]({json.dumps(call['arguments'])})")
                table.add_row("Result", JSON.from_data(call["result"]))
                console.print(Panel(table, title="[magenta]Tool Result[/magenta]", border_style="magenta"))
        elif step["type"] == "final_answer":
            console.print(
                Panel(
                    Markdown(result["draft_reply"]),
                    title=(
                        f"[green]Final Triage · Category: {result['category'].upper()} · "
                        f"Tools: {', '.join(result['unique_tools']) or 'none'} · "
                        f"{result['total_latency_ms']} ms[/green]"
                    ),
                    border_style="green",
                )
            )

    if result.get("hit_safety_cap"):
        console.print(
            Panel(
                f"[bold red]{result['warning']}[/bold red]",
                title="[red]SAFETY CAP TRIGGERED[/red]",
                border_style="red",
            )
        )


def render_batch_summary(batch: dict[str, Any]) -> None:
    table = Table(title="TicketPilot Week 2 — Batch Triage Summary", show_lines=True)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Subject", max_width=32)
    table.add_column("Category", style="bold", no_wrap=True)
    table.add_column("Expected", no_wrap=True)
    table.add_column("Tools Called", max_width=30)
    table.add_column("Rounds", justify="center", no_wrap=True)
    table.add_column("Escalated", justify="center", no_wrap=True)
    table.add_column("Draft Reply", max_width=44)

    for r in batch["results"]:
        cat = r["category"]
        exp = r.get("expected_category") or "-"
        cat_style = "green" if exp == "-" or cat == exp else "red"
        table.add_row(
            r["ticket_id"] or "-",
            r.get("subject") or "-",
            f"[{cat_style}]{cat}[/{cat_style}]",
            exp,
            ", ".join(r["tools_called"]) or "none",
            f"{r['tool_rounds']}/{r['max_steps']}",
            "YES" if r["escalated"] else "no",
            (r["draft_reply"][:115] + "…") if len(r["draft_reply"]) > 115 else r["draft_reply"],
        )

    console.print(table)
    console.print(
        Panel(
            f"[bold]Total:[/bold] {batch['total_tickets']}  |  "
            f"[bold]Expected Match:[/bold] {batch['accuracy_vs_expected']}  |  "
            f"[bold]Multi-Tool Tickets:[/bold] {batch['multi_tool_tickets']}  |  "
            f"[bold]Escalations:[/bold] {batch['escalations']} ({int(batch['escalation_rate'] * 100)}%)  |  "
            f"[bold]Safety Cap Hits:[/bold] {batch['safety_cap_hits']}\n"
            f"[bold]Categories:[/bold] {json.dumps(batch['category_counts'])}",
            title="Run Metrics",
            border_style="cyan",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TicketPilot Week 2: Multi-Tool Support Ticket Triage Agent"
    )
    parser.add_argument("query", nargs="?", help="Single ad-hoc support message")
    parser.add_argument("--batch", action="store_true", help="Triage all tickets in tickets.json")
    parser.add_argument("--ticket", help="Triage a single ticket ID from tickets.json (e.g., TKT-004)")
    parser.add_argument("--safety-test", action="store_true", help="Verify the loop safety cap")
    parser.add_argument("--demo", action="store_true", help="Run 3 showcase scenarios")
    parser.add_argument("--interactive", action="store_true", help="Start interactive CLI chat")
    parser.add_argument("--provider", choices=["gemini", "groq"], help="Override LLM_PROVIDER")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Max tool-call rounds (default: 5)")
    parser.add_argument("--mock", action="store_true", help="Offline preview mode (real Python tools)")
    parser.add_argument("--save-report", help="Optional path to write full JSON batch results")
    parser.add_argument("--full-raw", action="store_true", help="Show full unfiltered API response JSON")
    args = parser.parse_args(argv)

    render_banner()

    if args.safety_test:
        console.print(Rule("[bold red]Safety Cap Verification Test[/bold red]"))
        check = run_safety_cap_verification(
            max_steps=args.max_steps,
            provider=args.provider,
            mock=args.mock,
        )
        console.print("[bold]1. Confusing ticket run:[/bold]")
        render_result(check["confusing_ticket_run"], full_raw=args.full_raw)
        console.print("[bold]2. Deterministic forced-loop probe (verifies hard cap):[/bold]")
        render_result(check["forced_loop_probe"], full_raw=args.full_raw)
        if args.save_report:
            out = Path(args.save_report)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(check, indent=2), encoding="utf-8")
        return 0 if check["cap_verified"] else 1

    if args.batch:
        tickets = load_tickets()
        batch = run_batch_triage(
            tickets,
            provider=args.provider,
            max_steps=args.max_steps,
            mock=args.mock,
        )
        render_batch_summary(batch)
        if args.save_report:
            out = Path(args.save_report)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(batch, indent=2), encoding="utf-8")
            console.print(f"[dim]Saved JSON report to {out}[/dim]")
        return 0

    if args.ticket:
        tickets = load_tickets()
        match = next((t for t in tickets if t["id"].upper() == args.ticket.upper()), None)
        if not match:
            console.print(f"[bold red]Ticket '{args.ticket}' not found in tickets.json[/bold red]")
            return 1
        res = triage_ticket(match, provider=args.provider, max_steps=args.max_steps, mock=args.mock)
        render_result(res, full_raw=args.full_raw)
        return 0

    if args.demo:
        for idx, scenario in enumerate(DEMO_SCENARIOS, start=1):
            console.print(Rule(f"[bold cyan]Scenario {idx}/{len(DEMO_SCENARIOS)} · {scenario['title']}[/bold cyan]"))
            res = run_ticketpilot_turn(
                scenario["query"],
                provider=args.provider,
                max_steps=args.max_steps,
                mock=args.mock,
            )
            render_result(res, full_raw=args.full_raw)
        return 0

    if args.query:
        res = run_ticketpilot_turn(
            args.query,
            provider=args.provider,
            max_steps=args.max_steps,
            mock=args.mock,
        )
        render_result(res, full_raw=args.full_raw)
        return 0

    # Interactive mode
    console.print("[dim]Type a support message or ticket question, or 'exit' to quit.[/dim]\n")
    while True:
        try:
            user_input = console.input("[bold blue]You > [/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/dim]")
            break
        try:
            res = run_ticketpilot_turn(
                user_input,
                provider=args.provider,
                max_steps=args.max_steps,
                mock=args.mock,
            )
            render_result(res, full_raw=args.full_raw)
        except Exception as exc:
            console.print(Panel(f"[bold red]{exc}[/bold red]", title="Error", border_style="red"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
