"""Unit and glue-code tests for TicketPilot Week 2 (no API key required)."""

from __future__ import annotations

import json
import sys
import types as pytypes
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent
from tools import (
    ORDERS,
    TOOL_SCHEMAS,
    check_refund_eligibility,
    classify_ticket_category,
    escalate_to_human,
    execute_tool,
    get_escalation_log,
    get_gemini_function_declarations,
    get_groq_tools,
    lookup_customer,
    lookup_order_status,
    reset_escalation_log,
)


class TestWeek2ToolsAndData(unittest.TestCase):
    def setUp(self) -> None:
        reset_escalation_log()

    def test_tickets_json_has_10_to_15_tickets(self) -> None:
        tickets = agent.load_tickets()
        self.assertGreaterEqual(len(tickets), 10)
        self.assertLessEqual(len(tickets), 15)
        required_keys = {"id", "subject", "body", "customer_email", "order_id"}
        for t in tickets:
            self.assertTrue(required_keys.issubset(t.keys()))

    def test_order_db_and_lookup(self) -> None:
        self.assertGreaterEqual(len(ORDERS), 6)
        res = lookup_order_status("  a123 ")
        self.assertTrue(res["found"])
        self.assertEqual(res["order_id"], "A123")
        self.assertEqual(res["status"], "In Transit")

        missing = lookup_order_status("Z999")
        self.assertFalse(missing["found"])
        self.assertEqual(missing["status"], "not found")

    def test_lookup_customer(self) -> None:
        known = lookup_customer("PRIYA.SHARMA@EXAMPLE.COM")
        self.assertTrue(known["found"])
        self.assertEqual(known["order_ids"], ["A123", "D204"])
        self.assertFalse(lookup_customer("nobody@example.com")["found"])

    def test_classify_ticket_category_rules(self) -> None:
        self.assertEqual(classify_ticket_category("Where is my FedEx shipping tracking ETA?")["category"], "shipping")
        self.assertEqual(classify_ticket_category("Need a refund for a duplicate charge on my invoice")["category"], "billing")
        self.assertEqual(classify_ticket_category("Web app crashes with a 500 error on login")["category"], "bug")
        self.assertEqual(classify_ticket_category("Hello, quick question about office hours")["category"], "other")

    def test_check_refund_eligibility_states(self) -> None:
        eligible = check_refund_eligibility("B456")
        self.assertTrue(eligible["found"])
        self.assertTrue(eligible["eligible"])
        self.assertEqual(eligible["refund_status"], "eligible")

        already = check_refund_eligibility("E512")
        self.assertTrue(already["found"])
        self.assertFalse(already["eligible"])
        self.assertEqual(already["refund_status"], "already_issued")

        expired = check_refund_eligibility("G310")
        self.assertTrue(expired["found"])
        self.assertFalse(expired["eligible"])
        self.assertEqual(expired["refund_status"], "ineligible")

        final_sale = check_refund_eligibility("H905")
        self.assertTrue(final_sale["final_sale"])
        self.assertFalse(final_sale["eligible"])

        missing = check_refund_eligibility("Z999")
        self.assertFalse(missing["found"])
        self.assertEqual(missing["refund_status"], "not found")

    def test_escalate_to_human_logs_usage(self) -> None:
        res = escalate_to_human("Chargeback threat", ticket_id="TKT-011", priority="urgent")
        self.assertTrue(res["escalated"])
        self.assertEqual(res["queue"], "tier-2-urgent")
        self.assertEqual(len(get_escalation_log()), 1)

    def test_schemas_and_execute_tool(self) -> None:
        names = {s["name"] for s in TOOL_SCHEMAS}
        self.assertEqual(
            names,
            {
                "classify_ticket_category",
                "lookup_order_status",
                "lookup_customer",
                "check_refund_eligibility",
                "escalate_to_human",
            },
        )
        self.assertEqual(len(get_groq_tools()), 5)
        self.assertEqual(len(get_gemini_function_declarations()), 5)

        bad_tool = execute_tool("nonexistent_tool", {})
        self.assertFalse(bad_tool["found"])
        bad_args = execute_tool("lookup_order_status", {"wrong_param": "A123"})
        self.assertFalse(bad_args["found"])


class TestWeek2AgentLoop(unittest.TestCase):
    def setUp(self) -> None:
        reset_escalation_log()

    def test_preview_batch_runs_all_tickets_and_uses_multiple_tools(self) -> None:
        batch = agent.run_batch_triage(mock=True)
        self.assertEqual(batch["total_tickets"], len(agent.load_tickets()))
        self.assertGreaterEqual(batch["multi_tool_tickets"], 1)
        self.assertGreaterEqual(batch["escalations"], 1)
        self.assertEqual(batch["safety_cap_hits"], 0)
        for r in batch["results"]:
            self.assertIn(r["category"], agent.VALID_CATEGORIES)
            self.assertTrue(r["draft_reply"])

    def test_safety_cap_stops_forced_loop_and_logs_warning(self) -> None:
        with self.assertLogs("ticketpilot", level="WARNING") as cm:
            check = agent.run_safety_cap_verification(max_steps=5, mock=True)
        self.assertTrue(check["cap_verified"])
        probe = check["forced_loop_probe"]
        self.assertTrue(probe["hit_safety_cap"])
        self.assertEqual(probe["tool_rounds"], 5)
        self.assertTrue(any("safety cap" in msg.lower() for msg in cm.output))

    def test_groq_multi_round_loop_and_safety_cap(self) -> None:
        class FakeObj:
            def __init__(self, data: dict):
                self._data = data
                for k, v in data.items():
                    setattr(self, k, v)

            def model_dump(self, **kwargs):
                return self._data

        class FakeGroqInfinite:
            def __init__(self, api_key: str):
                self.chat = pytypes.SimpleNamespace(
                    completions=pytypes.SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):
                msg = FakeObj(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            FakeObj(
                                {
                                    "id": "call_loop",
                                    "type": "function",
                                    "function": FakeObj(
                                        {
                                            "name": "classify_ticket_category",
                                            "arguments": json.dumps({"text": "loop"}),
                                        }
                                    ),
                                }
                            )
                        ],
                    }
                )
                return FakeObj(
                    {
                        "id": "chatcmpl-loop",
                        "model": kwargs["model"],
                        "choices": [FakeObj({"message": msg})],
                    }
                )

        fake_mod = pytypes.ModuleType("groq")
        fake_mod.Groq = FakeGroqInfinite

        with mock.patch.dict(sys.modules, {"groq": fake_mod}), mock.patch.dict(
            "os.environ", {"GROQ_API_KEY": "fake-key"}
        ), self.assertLogs("ticketpilot", level="WARNING"):
            res = agent._run_groq_loop("Keep looping", model="llama-3.3-70b-versatile", max_steps=3)

        self.assertTrue(res["hit_safety_cap"])
        self.assertEqual(res["tool_rounds"], 3)

    def test_gemini_multi_round_loop_and_json_parse(self) -> None:
        captured_contents = []

        class FakeContent:
            def __init__(self, role, parts):
                self.role = role
                self.parts = parts

        class FakePart:
            @staticmethod
            def from_text(text):
                return {"text": text}

            @staticmethod
            def from_function_response(name, response, id=None):
                return {"function_response": {"name": name, "response": response, "id": id}}

        class FakeTool:
            def __init__(self, function_declarations):
                self.function_declarations = function_declarations

        class FakeConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeResponse:
            def __init__(self, function_calls=None, text="", candidate_content=None):
                self.function_calls = function_calls or []
                self.text = text
                self.candidates = [pytypes.SimpleNamespace(content=candidate_content)]

            def model_dump(self, **kwargs):
                return {"ok": True}

        class FakeModels:
            def __init__(self):
                self.turn = 0

            def generate_content(self, model, contents, config):
                captured_contents.append(list(contents))
                self.turn += 1
                if self.turn == 1:
                    fc = pytypes.SimpleNamespace(
                        name="lookup_order_status", args={"order_id": "B456"}, id="fc-1"
                    )
                    return FakeResponse(
                        function_calls=[fc],
                        candidate_content=FakeContent("model", [{"fc": "B456"}]),
                    )
                if self.turn == 2:
                    fc = pytypes.SimpleNamespace(
                        name="check_refund_eligibility", args={"order_id": "B456"}, id="fc-2"
                    )
                    return FakeResponse(
                        function_calls=[fc],
                        candidate_content=FakeContent("model", [{"fc": "refund"}]),
                    )
                return FakeResponse(
                    text=json.dumps(
                        {
                            "category": "billing",
                            "summary": "Delivered keyboard eligible for refund.",
                            "reply": "Order B456 was delivered 4 days ago and is eligible for a full refund.",
                        }
                    )
                )

        class FakeClient:
            def __init__(self, api_key):
                self.models = FakeModels()

        fake_types_mod = pytypes.SimpleNamespace(
            Tool=FakeTool,
            GenerateContentConfig=FakeConfig,
            Content=FakeContent,
            Part=FakePart,
        )
        fake_genai_mod = pytypes.ModuleType("google.genai")
        fake_genai_mod.Client = FakeClient
        fake_genai_mod.types = fake_types_mod
        fake_google_mod = pytypes.ModuleType("google")
        fake_google_mod.genai = fake_genai_mod

        with mock.patch.dict(
            sys.modules, {"google": fake_google_mod, "google.genai": fake_genai_mod}
        ), mock.patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}):
            res = agent._run_gemini_loop("Refund for B456?", model="gemini-3.5-flash-lite")

        self.assertEqual(res["category"], "billing")
        self.assertEqual(res["tool_rounds"], 2)
        self.assertFalse(res["hit_safety_cap"])
        self.assertEqual(res["unique_tools"], ["lookup_order_status", "check_refund_eligibility"])
        self.assertIn("eligible for a full refund", res["draft_reply"])
        self.assertEqual(len(captured_contents), 3)


if __name__ == "__main__":
    unittest.main()
