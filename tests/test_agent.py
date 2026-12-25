"""Unit and glue-code tests for TicketPilot Week 1 (no API key required)."""

from __future__ import annotations

import json
import sys
import types as pytypes
import unittest
from pathlib import Path
from unittest import mock

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent
from tools import (
    ORDERS,
    TOOL_SCHEMAS,
    execute_tool,
    get_gemini_function_declarations,
    get_groq_tools,
    lookup_customer,
    lookup_order_status,
)


class TestToolsAndSchemas(unittest.TestCase):
    def test_order_db_has_5_to_6_orders(self) -> None:
        self.assertGreaterEqual(len(ORDERS), 5)
        self.assertLessEqual(len(ORDERS), 6)

    def test_lookup_known_order_case_insensitive(self) -> None:
        res = lookup_order_status("  a123 ")
        self.assertTrue(res["found"])
        self.assertEqual(res["order_id"], "A123")
        self.assertEqual(res["status"], "In Transit")

    def test_lookup_unknown_order_returns_not_found(self) -> None:
        res = lookup_order_status("Z999")
        self.assertFalse(res["found"])
        self.assertEqual(res["status"], "not found")
        self.assertIn("Z999", res["message"])

    def test_lookup_customer_known_and_unknown(self) -> None:
        known = lookup_customer("PRIYA.SHARMA@EXAMPLE.COM")
        self.assertTrue(known["found"])
        self.assertEqual(known["order_ids"], ["A123", "D204"])

        unknown = lookup_customer("nobody@example.com")
        self.assertFalse(unknown["found"])
        self.assertEqual(unknown["status"], "not found")

    def test_execute_tool_error_handling(self) -> None:
        bad_tool = execute_tool("nonexistent_tool", {})
        self.assertFalse(bad_tool["found"])
        self.assertIn("Unknown tool", bad_tool["error"])

        bad_args = execute_tool("lookup_order_status", {"wrong_param": "A123"})
        self.assertFalse(bad_args["found"])
        self.assertIn("Invalid arguments", bad_args["error"])

    def test_schemas_are_well_formed(self) -> None:
        names = {s["name"] for s in TOOL_SCHEMAS}
        self.assertEqual(names, {"lookup_order_status", "lookup_customer"})
        for schema in TOOL_SCHEMAS:
            self.assertTrue(schema["description"])
            self.assertEqual(schema["parameters"]["type"], "object")
            self.assertIn("properties", schema["parameters"])
            self.assertIn("required", schema["parameters"])

        groq_tools = get_groq_tools()
        self.assertEqual(len(groq_tools), 2)
        self.assertTrue(all(t["type"] == "function" for t in groq_tools))

        gemini_decls = get_gemini_function_declarations()
        self.assertEqual(len(gemini_decls), 2)


class TestAgentLoop(unittest.TestCase):
    def test_preview_known_order(self) -> None:
        res = agent.run_ticketpilot_turn("What's the status of order A123?", mock=True)
        self.assertEqual(res["mode"], "preview")
        self.assertEqual(res["steps"][0]["type"], "tool_call")
        self.assertEqual(res["steps"][0]["calls"][0]["name"], "lookup_order_status")
        self.assertEqual(res["steps"][0]["calls"][0]["arguments"], {"order_id": "A123"})
        self.assertIn("In Transit", res["final_answer"])

    def test_preview_unknown_order(self) -> None:
        res = agent.run_ticketpilot_turn("Check order Z999 please", mock=True)
        self.assertEqual(res["steps"][0]["calls"][0]["result"]["status"], "not found")
        self.assertIn("not found", res["final_answer"].lower())

    def test_preview_multi_tool_chain(self) -> None:
        res = agent.run_ticketpilot_turn(
            "Look up customer priya.sharma@example.com and check her orders", mock=True
        )
        tool_steps = [s for s in res["steps"] if s["type"] == "tool_call"]
        self.assertEqual(len(tool_steps), 2)
        self.assertEqual(tool_steps[0]["calls"][0]["name"], "lookup_customer")
        self.assertEqual(
            {c["arguments"]["order_id"] for c in tool_steps[1]["calls"]},
            {"A123", "D204"},
        )
        self.assertIn("Priya Sharma", res["final_answer"])
        self.assertIn("Delayed", res["final_answer"])

    def test_groq_live_loop_glue_code(self) -> None:
        """Verify Groq tool-call parsing and role='tool' round-trip using a fake SDK client."""
        captured_calls = []

        class FakeObj:
            def __init__(self, data: dict):
                self._data = data
                for k, v in data.items():
                    setattr(self, k, v)

            def model_dump(self, **kwargs):
                return self._data

        tool_call_msg = FakeObj(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    FakeObj(
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": FakeObj(
                                {
                                    "name": "lookup_order_status",
                                    "arguments": json.dumps({"order_id": "B456"}),
                                }
                            ),
                        }
                    )
                ],
            }
        )
        final_msg = FakeObj(
            {
                "role": "assistant",
                "content": "Order B456 has been delivered via UPS.",
                "tool_calls": [],
            }
        )

        class FakeCompletions:
            def __init__(self):
                self.turn = 0

            def create(self, **kwargs):
                captured_calls.append(kwargs)
                self.turn += 1
                msg = tool_call_msg if self.turn == 1 else final_msg
                return FakeObj(
                    {
                        "id": f"chatcmpl-{self.turn}",
                        "model": kwargs["model"],
                        "choices": [FakeObj({"message": msg})],
                    }
                )

        class FakeGroq:
            def __init__(self, api_key: str):
                self.api_key = api_key
                self.chat = pytypes.SimpleNamespace(completions=FakeCompletions())

        fake_groq_mod = pytypes.ModuleType("groq")
        fake_groq_mod.Groq = FakeGroq

        with mock.patch.dict(sys.modules, {"groq": fake_groq_mod}), mock.patch.dict(
            "os.environ", {"GROQ_API_KEY": "test-fake-key-for-unit-test"}
        ):
            res = agent._run_groq_loop("Where is order B456?", model="llama-3.3-70b-versatile")

        self.assertEqual(res["mode"], "live")
        self.assertEqual(res["provider"], "groq")
        self.assertEqual(res["final_answer"], "Order B456 has been delivered via UPS.")
        # Verify the second request includes the role="tool" message with real Python DB output
        second_messages = captured_calls[1]["messages"]
        tool_msgs = [m for m in second_messages if isinstance(m, dict) and m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        tool_payload = json.loads(tool_msgs[0]["content"])
        self.assertTrue(tool_payload["found"])
        self.assertEqual(tool_payload["status"], "Delivered")

    def test_gemini_live_loop_glue_code(self) -> None:
        """Verify Gemini function_calls parsing and role='tool' round-trip using fake SDK types."""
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
                out = {"function_response": {"name": name, "response": response}}
                if id is not None:
                    out["function_response"]["id"] = id
                return out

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
                return {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": (
                                    [{"function_call": {"name": fc.name, "args": fc.args}}]
                                    for fc in self.function_calls
                                ),
                            }
                        }
                    ]
                    if self.function_calls
                    else [{"content": {"role": "model", "parts": [{"text": self.text}]}}]
                }

        fc = pytypes.SimpleNamespace(name="lookup_order_status", args={"order_id": "A123"}, id="fc-1")

        class FakeModels:
            def __init__(self):
                self.turn = 0

            def generate_content(self, model, contents, config):
                captured_contents.append(list(contents))
                self.turn += 1
                if self.turn == 1:
                    return FakeResponse(
                        function_calls=[fc],
                        candidate_content=FakeContent("model", [{"function_call": {"name": "lookup_order_status", "args": {"order_id": "A123"}}}]),
                    )
                return FakeResponse(text="Order A123 is currently In Transit via FedEx.")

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
            sys.modules,
            {"google": fake_google_mod, "google.genai": fake_genai_mod},
        ), mock.patch.dict(
            "os.environ", {"GEMINI_API_KEY": "test-fake-key-for-unit-test"}
        ):
            res = agent._run_gemini_loop("Status of A123?", model="gemini-3.5-flash-lite")

        self.assertEqual(res["mode"], "live")
        self.assertEqual(res["provider"], "gemini")
        self.assertIn("In Transit", res["final_answer"])
        # Second call must include a role="user" Content with function_response containing real Python tool output
        second_turn_contents = captured_contents[1]
        tool_content = second_turn_contents[-1]
        self.assertEqual(tool_content.role, "user")
        fr = tool_content.parts[0]["function_response"]
        self.assertEqual(fr["name"], "lookup_order_status")
        self.assertEqual(fr["response"]["status"], "In Transit")


if __name__ == "__main__":
    unittest.main()
