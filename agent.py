"""
TicketPilot — Support Ticket Triage Agent (Week 1: Tool Calling)
=================================================================
Demonstrates a real, manual LLM tool-calling loop from end to end:
  1. Sends the user's question + explicit JSON tool schemas to the LLM
  2. Prints the raw API response showing the tool call the model chose
  3. Executes the matching Python function locally (`lookup_order_status`
     or `lookup_customer`)
  4. Sends the tool result back to the LLM as a tool response message
  5. Repeats if the model chains another tool, then prints the final answer

Supports BOTH free-tier providers:
  - Google Gemini API (`google-genai` SDK) — default
  - Groq API (`groq` SDK)

Usage:
  python agent.py "What's the status of order A123?"
  python agent.py --demo
  python agent.py --interactive
  python agent.py --provider groq --demo
  python agent.py --mock --demo   # Offline preview (clearly labeled)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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
    get_gemini_function_declarations,
    get_groq_tools,
)

# Load variables from .env (never commit .env!)
load_dotenv()

console = Console()

SYSTEM_PROMPT = (
    "You are TicketPilot, a concise, accurate, and friendly customer support "
    "triage agent. ALWAYS use the provided tools to look up order statuses and "
    "customer profiles instead of guessing. If a tool returns 'not found', "
    "honestly tell the user that the order or customer could not be found and "
    "never invent tracking details, ETAs, or items. When a customer asks about "
    "their orders by email, call lookup_customer first and then call "
    "lookup_order_status for the relevant order ID(s) before answering."
)

DEMO_SCENARIOS = [
    {
        "id": "known-order",
        "title": "Known Order Lookup",
        "badge": "Single Tool Call",
        "query": "What's the status of order A123?",
    },
    {
        "id": "unknown-order",
        "title": "Unknown Order (Anti-Hallucination Check)",
        "badge": "Honest Not-Found",
        "query": "Can you check the shipping status of order Z999?",
    },
    {
        "id": "multi-tool-chain",
        "title": "Customer → Order Chaining (Stretch Goal)",
        "badge": "Multi-Step Chain",
        "query": (
            "Can you look up customer priya.sharma@example.com and tell me "
            "the current status of all her orders?"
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


# ---------------------------------------------------------------------------
# Manual tool-calling loop: Google Gemini (google-genai SDK)
# ---------------------------------------------------------------------------
def _run_gemini_loop(
    user_message: str,
    model: str,
    max_steps: int = 5,
) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not _is_real_key(api_key):
        raise RuntimeError(
            "GEMINI_API_KEY is not set in your .env file. "
            "Copy .env.example to .env and add your free key from https://aistudio.google.com/apikey"
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    tool = types.Tool(function_declarations=get_gemini_function_declarations())
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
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

    for step_num in range(1, max_steps + 1):
        step_start = time.perf_counter()
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        latency_ms = round((time.perf_counter() - step_start) * 1000)

        raw_payload = _safe_dump(response)
        function_calls = list(getattr(response, "function_calls", None) or [])

        if function_calls:
            # Append the model's exact tool-call Content block to history
            if getattr(response, "candidates", None):
                contents.append(response.candidates[0].content)

            call_records = []
            response_parts = []
            for fc in function_calls:
                fc_name = fc.name
                fc_args = dict(fc.args) if fc.args is not None else {}
                fc_id = getattr(fc, "id", None)

                result = execute_tool(fc_name, fc_args)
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

            # Append tool output back to conversation.
            # Gemini's GenerateContent API requires role="user" for function_response parts.
            contents.append(types.Content(role="user", parts=response_parts))

            steps.append(
                {
                    "step": step_num,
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
                "step": step_num,
                "type": "final_answer",
                "latency_ms": latency_ms,
                "raw_response": raw_payload,
                "text": final_text,
            }
        )
        return {
            "provider": "gemini",
            "model": model,
            "mode": "live",
            "user_message": user_message,
            "steps": steps,
            "final_answer": final_text,
            "total_latency_ms": round((time.perf_counter() - overall_start) * 1000),
        }

    return {
        "provider": "gemini",
        "model": model,
        "mode": "live",
        "user_message": user_message,
        "steps": steps,
        "final_answer": "Reached maximum tool-calling iterations without a final response.",
        "total_latency_ms": round((time.perf_counter() - overall_start) * 1000),
    }


# ---------------------------------------------------------------------------
# Manual tool-calling loop: Groq (groq SDK, OpenAI-compatible schema)
# ---------------------------------------------------------------------------
def _run_groq_loop(
    user_message: str,
    model: str,
    max_steps: int = 5,
) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY")
    if not _is_real_key(api_key):
        raise RuntimeError(
            "GROQ_API_KEY is not set in your .env file. "
            "Copy .env.example to .env and add your free key from https://console.groq.com/keys"
        )

    from groq import Groq

    client = Groq(api_key=api_key)
    tools = get_groq_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    steps: list[dict[str, Any]] = []
    overall_start = time.perf_counter()

    for step_num in range(1, max_steps + 1):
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
            # Append exact assistant message containing tool_calls
            messages.append(_safe_dump(message))

            call_records = []
            for tc in tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                result = execute_tool(fn_name, fn_args)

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
                    "step": step_num,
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
                "step": step_num,
                "type": "final_answer",
                "latency_ms": latency_ms,
                "raw_response": raw_payload,
                "text": final_text,
            }
        )
        return {
            "provider": "groq",
            "model": model,
            "mode": "live",
            "user_message": user_message,
            "steps": steps,
            "final_answer": final_text,
            "total_latency_ms": round((time.perf_counter() - overall_start) * 1000),
        }

    return {
        "provider": "groq",
        "model": model,
        "mode": "live",
        "user_message": user_message,
        "steps": steps,
        "final_answer": "Reached maximum tool-calling iterations without a final response.",
        "total_latency_ms": round((time.perf_counter() - overall_start) * 1000),
    }


# ---------------------------------------------------------------------------
# Explicit offline preview mode (simulated LLM decisions, REAL Python tools)
# ---------------------------------------------------------------------------
def _run_mock_loop(user_message: str) -> dict[str, Any]:
    """
    Simulate the LLM's tool-call decisions locally while executing the REAL
    Python tool functions in tools.py. Always marked mode="preview".
    """
    overall_start = time.perf_counter()
    steps: list[dict[str, Any]] = []
    step_num = 1

    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", user_message)
    order_matches = re.findall(r"\b([A-Za-z]\d{3})\b", user_message)

    customer_result: dict[str, Any] | None = None
    order_results: list[dict[str, Any]] = []

    if email_match:
        email = email_match.group(0)
        args = {"email": email}
        customer_result = execute_tool("lookup_customer", args)
        steps.append(
            {
                "step": step_num,
                "type": "tool_call",
                "latency_ms": 14,
                "raw_response": {
                    "note": "PREVIEW MODE — Simulated LLM tool_call payload (add .env key for live LLM)",
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"function_call": {"name": "lookup_customer", "args": args}}],
                            }
                        }
                    ],
                },
                "calls": [
                    {
                        "id": f"preview-call-{step_num}",
                        "name": "lookup_customer",
                        "arguments": args,
                        "result": customer_result,
                    }
                ],
            }
        )
        step_num += 1

        if customer_result.get("found"):
            chained_ids = list(customer_result.get("order_ids", []))
            if chained_ids:
                call_records = []
                fc_parts = []
                for idx, oid in enumerate(chained_ids, start=1):
                    o_args = {"order_id": oid}
                    res = execute_tool("lookup_order_status", o_args)
                    order_results.append(res)
                    call_records.append(
                        {
                            "id": f"preview-call-{step_num}-{idx}",
                            "name": "lookup_order_status",
                            "arguments": o_args,
                            "result": res,
                        }
                    )
                    fc_parts.append(
                        {"function_call": {"name": "lookup_order_status", "args": o_args}}
                    )
                steps.append(
                    {
                        "step": step_num,
                        "type": "tool_call",
                        "latency_ms": 18,
                        "raw_response": {
                            "note": "PREVIEW MODE — Simulated LLM chained tool_call payload",
                            "candidates": [{"content": {"role": "model", "parts": fc_parts}}],
                        },
                        "calls": call_records,
                    }
                )
                step_num += 1

    elif order_matches:
        call_records = []
        fc_parts = []
        for idx, raw_oid in enumerate(dict.fromkeys(m.upper() for m in order_matches), start=1):
            o_args = {"order_id": raw_oid}
            res = execute_tool("lookup_order_status", o_args)
            order_results.append(res)
            call_records.append(
                {
                    "id": f"preview-call-{step_num}-{idx}",
                    "name": "lookup_order_status",
                    "arguments": o_args,
                    "result": res,
                }
            )
            fc_parts.append({"function_call": {"name": "lookup_order_status", "args": o_args}})

        steps.append(
            {
                "step": step_num,
                "type": "tool_call",
                "latency_ms": 12,
                "raw_response": {
                    "note": "PREVIEW MODE — Simulated LLM tool_call payload (add .env key for live LLM)",
                    "candidates": [{"content": {"role": "model", "parts": fc_parts}}],
                },
                "calls": call_records,
            }
        )
        step_num += 1

    # Compose honest, tool-grounded answer strictly from tool output
    if customer_result and not customer_result.get("found"):
        final_text = (
            f"I couldn't find a customer account for **{customer_result['email']}**. "
            "Please double-check the email address and try again."
        )
    elif customer_result and customer_result.get("found"):
        lines = [
            f"Here's the account summary for **{customer_result['name']}** "
            f"({customer_result['tier']} tier, {customer_result['open_tickets']} open ticket(s)):"
        ]
        for o in order_results:
            if o.get("found"):
                eta_part = f" | ETA: {o['eta']}" if o.get("eta") else ""
                lines.append(
                    f"- **Order {o['order_id']}** ({o['item']}): **{o['status']}**"
                    f"{eta_part} — {o['last_update']}"
                )
        final_text = "\n".join(lines)
    elif order_results:
        lines = []
        for o in order_results:
            if o.get("found"):
                tracking = (
                    f" via {o['carrier']} (`{o['tracking_number']}`)"
                    if o.get("tracking_number")
                    else ""
                )
                eta = f" Expected delivery: **{o['eta']}**." if o.get("eta") else ""
                lines.append(
                    f"Order **{o['order_id']}** ({o['item']}) is currently **{o['status']}**"
                    f"{tracking}.{eta} Latest update: {o['last_update']}."
                )
            else:
                lines.append(
                    f"I checked our system, and order **{o['order_id']}** was **not found**. "
                    "Please verify the order ID (e.g., A123, B456, C789, D204, E512, or F880) and try again."
                )
        final_text = "\n".join(lines)
    else:
        final_text = (
            "Hi! I'm TicketPilot. Ask me about an order ID (like `A123`, `D204`, or an unknown ID like `Z999`) "
            "or a customer email (like `priya.sharma@example.com`)."
        )

    steps.append(
        {
            "step": step_num,
            "type": "final_answer",
            "latency_ms": 9,
            "raw_response": {
                "note": "PREVIEW MODE — Simulated final LLM text after receiving tool result",
                "text": final_text,
            },
            "text": final_text,
        }
    )

    return {
        "provider": "preview",
        "model": "offline-simulator",
        "mode": "preview",
        "user_message": user_message,
        "steps": steps,
        "final_answer": final_text,
        "total_latency_ms": round((time.perf_counter() - overall_start) * 1000),
    }


def run_ticketpilot_turn(
    user_message: str,
    *,
    provider: str | None = None,
    max_steps: int = 5,
    mock: bool = False,
) -> dict[str, Any]:
    """Run one complete user query through the TicketPilot tool-calling loop."""
    if mock:
        return _run_mock_loop(user_message)

    chosen_provider, model = detect_provider(provider)
    if chosen_provider == "gemini":
        return _run_gemini_loop(user_message, model=model, max_steps=max_steps)
    return _run_groq_loop(user_message, model=model, max_steps=max_steps)


# ---------------------------------------------------------------------------
# Pretty terminal rendering (built to look crisp in LinkedIn screenshots!)
# ---------------------------------------------------------------------------
def _compact_raw_tool_view(raw_response: dict[str, Any], provider: str) -> dict[str, Any]:
    """Highlight the most informative parts of the raw API response."""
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
    banner.append("  ·  Support Ticket Triage Agent  ", style="bold white")
    banner.append("(Week 1: Tool Calling)\n", style="dim")
    banner.append("Tools registered: ", style="dim")
    banner.append(", ".join(schema["name"] for schema in TOOL_SCHEMAS), style="green")
    console.print(Panel(banner, border_style="cyan", padding=(0, 2)))


def render_result(result: dict[str, Any], *, full_raw: bool = False) -> None:
    mode_tag = (
        "[bold green]LIVE API[/bold green]"
        if result["mode"] == "live"
        else "[bold yellow]PREVIEW / SIMULATED LLM[/bold yellow]"
    )
    console.print(
        Panel(
            f"[bold white]{result['user_message']}[/bold white]",
            title=f"User Query  ·  {mode_tag}  ·  {result['provider']} ({result['model']})",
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
                    title=f"[yellow]Step {step['step']} · Raw LLM Response (Tool Call Decision) · {step['latency_ms']} ms[/yellow]",
                    border_style="yellow",
                )
            )
            for call in step["calls"]:
                table = Table(show_header=False, box=None, padding=(0, 1))
                table.add_column("Field", style="bold magenta", width=12)
                table.add_column("Value")
                table.add_row("Function", f"[bold]{call['name']}[/bold]({json.dumps(call['arguments'])})")
                table.add_row("Result", JSON.from_data(call["result"]))
                console.print(
                    Panel(
                        table,
                        title="[magenta]Python Tool Execution → Sending Tool Result Back to LLM[/magenta]",
                        border_style="magenta",
                    )
                )
        elif step["type"] == "final_answer":
            console.print(
                Panel(
                    Markdown(result["final_answer"]),
                    title=f"[green]Step {step['step']} · Final Tool-Grounded Answer · {step['latency_ms']} ms (total {result['total_latency_ms']} ms)[/green]",
                    border_style="green",
                )
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TicketPilot: Week 1 Tool-Calling Support Ticket Triage Agent"
    )
    parser.add_argument("query", nargs="?", help="Single user question to ask TicketPilot")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run all 3 showcase scenarios (known order, unknown order, multi-tool chain)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive CLI chat session",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq"],
        help="Override LLM_PROVIDER from .env",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use offline preview mode (simulated LLM decisions + real Python tool calls)",
    )
    parser.add_argument(
        "--full-raw",
        action="store_true",
        help="Print the entire unfiltered raw API response JSON",
    )
    args = parser.parse_args(argv)

    render_banner()

    if args.demo:
        for idx, scenario in enumerate(DEMO_SCENARIOS, start=1):
            console.print(Rule(f"[bold cyan]Scenario {idx}/3 · {scenario['title']} ({scenario['badge']})[/bold cyan]"))
            result = run_ticketpilot_turn(
                scenario["query"],
                provider=args.provider,
                mock=args.mock,
            )
            render_result(result, full_raw=args.full_raw)
        return 0

    if args.query:
        result = run_ticketpilot_turn(
            args.query,
            provider=args.provider,
            mock=args.mock,
        )
        render_result(result, full_raw=args.full_raw)
        return 0

    # Default to interactive mode
    console.print("[dim]Type a question (e.g., 'What is the status of order A123?'), or 'exit' to quit.[/dim]\n")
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
            result = run_ticketpilot_turn(
                user_input,
                provider=args.provider,
                mock=args.mock,
            )
            render_result(result, full_raw=args.full_raw)
        except Exception as exc:
            console.print(Panel(f"[bold red]{exc}[/bold red]", title="Error", border_style="red"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
