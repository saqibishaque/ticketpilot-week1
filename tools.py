"""
TicketPilot — Tool Definitions & Mock Support Database
======================================================
Defines the real Python functions that the LLM can choose to call,
along with explicit JSON schemas describing their names, purposes,
and parameter types.
"""

from __future__ import annotations

from typing import Any, Callable

# ---------------------------------------------------------------------------
# Simulated support database (6 orders + 4 customers)
# ---------------------------------------------------------------------------
ORDERS: dict[str, dict[str, Any]] = {
    "A123": {
        "order_id": "A123",
        "customer_email": "priya.sharma@example.com",
        "item": "Wireless Noise-Canceling Headphones",
        "total_usd": 149.99,
        "status": "In Transit",
        "carrier": "FedEx",
        "tracking_number": "FX-8841-2093",
        "eta": "2026-12-28",
        "last_update": "Departed Memphis distribution hub",
    },
    "B456": {
        "order_id": "B456",
        "customer_email": "daniel.okafor@example.com",
        "item": "Ergonomic Mechanical Keyboard",
        "total_usd": 112.50,
        "status": "Delivered",
        "carrier": "UPS",
        "tracking_number": "1Z-9042-7712",
        "eta": "2026-12-22",
        "last_update": "Left at front porch — signed by D. Okafor",
    },
    "C789": {
        "order_id": "C789",
        "customer_email": "sofia.mendez@example.com",
        "item": "USB-C 10-in-1 Docking Station",
        "total_usd": 79.00,
        "status": "Processing",
        "carrier": "Pending assignment",
        "tracking_number": None,
        "eta": "2026-12-31",
        "last_update": "Payment verified; queued for warehouse packing",
    },
    "D204": {
        "order_id": "D204",
        "customer_email": "priya.sharma@example.com",
        "item": "4K Webcam with Ring Light",
        "total_usd": 89.95,
        "status": "Delayed",
        "carrier": "DHL",
        "tracking_number": "DHL-5520-8831",
        "eta": "2026-12-30",
        "last_update": "Weather delay at regional sorting facility",
    },
    "E512": {
        "order_id": "E512",
        "customer_email": "liam.chen@example.com",
        "item": "Adjustable Aluminum Laptop Stand",
        "total_usd": 49.00,
        "status": "Cancelled",
        "carrier": None,
        "tracking_number": None,
        "eta": None,
        "last_update": "Cancelled at customer request; refund issued within 3-5 business days",
    },
    "F880": {
        "order_id": "F880",
        "customer_email": "daniel.okafor@example.com",
        "item": "Smart Desk Lamp (Warm/Cool LED)",
        "total_usd": 64.00,
        "status": "Out for Delivery",
        "carrier": "UPS",
        "tracking_number": "1Z-6619-3304",
        "eta": "2026-12-26",
        "last_update": "On delivery vehicle — expected before 7:00 PM local time",
    },
}

CUSTOMERS: dict[str, dict[str, Any]] = {
    "priya.sharma@example.com": {
        "name": "Priya Sharma",
        "email": "priya.sharma@example.com",
        "tier": "Pro",
        "open_tickets": 1,
        "order_ids": ["A123", "D204"],
        "preferred_contact": "Email",
    },
    "daniel.okafor@example.com": {
        "name": "Daniel Okafor",
        "email": "daniel.okafor@example.com",
        "tier": "Standard",
        "open_tickets": 0,
        "order_ids": ["B456", "F880"],
        "preferred_contact": "SMS",
    },
    "sofia.mendez@example.com": {
        "name": "Sofia Mendez",
        "email": "sofia.mendez@example.com",
        "tier": "Enterprise",
        "open_tickets": 2,
        "order_ids": ["C789"],
        "preferred_contact": "Slack",
    },
    "liam.chen@example.com": {
        "name": "Liam Chen",
        "email": "liam.chen@example.com",
        "tier": "Standard",
        "open_tickets": 0,
        "order_ids": ["E512"],
        "preferred_contact": "Email",
    },
}


# ---------------------------------------------------------------------------
# Tool functions (executed locally in Python when the LLM requests them)
# ---------------------------------------------------------------------------
def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current shipping status of an order by its ID."""
    normalized_id = str(order_id).strip().upper()
    order = ORDERS.get(normalized_id)
    if not order:
        return {
            "found": False,
            "order_id": normalized_id,
            "status": "not found",
            "message": f"No order found with ID '{normalized_id}'. Please double-check the order ID.",
        }
    return {"found": True, **order}


def lookup_customer(email: str) -> dict[str, Any]:
    """Look up a customer profile and associated order IDs by email address."""
    normalized_email = str(email).strip().lower()
    customer = CUSTOMERS.get(normalized_email)
    if not customer:
        return {
            "found": False,
            "email": normalized_email,
            "status": "not found",
            "message": f"No customer account found for email '{normalized_email}'.",
        }
    return {"found": True, **customer}


# Registry mapping tool names -> Python callables
TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


# ---------------------------------------------------------------------------
# Explicit JSON tool schemas (provider-neutral source of truth)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_order_status",
        "description": (
            "Look up the current shipping status, carrier, tracking number, ETA, "
            "and latest delivery update of a customer order by its order ID (for example, A123)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The unique order identifier, such as 'A123' or 'B456'.",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "lookup_customer",
        "description": (
            "Look up a customer's profile, membership tier, open support ticket count, "
            "and list of associated order IDs using their email address."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "email": {
                    "type": "string",
                    "description": "The customer's email address, such as 'priya.sharma@example.com'.",
                }
            },
            "required": ["email"],
        },
    },
]


def get_groq_tools() -> list[dict[str, Any]]:
    """Convert provider-neutral TOOL_SCHEMAS into Groq/OpenAI chat tools format."""
    return [{"type": "function", "function": schema} for schema in TOOL_SCHEMAS]


def get_gemini_function_declarations() -> list[dict[str, Any]]:
    """Return function declarations formatted for google-genai Tool(function_declarations=...)."""
    return list(TOOL_SCHEMAS)


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Safely execute a registered tool by name and return a JSON-serializable dict."""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return {
            "found": False,
            "error": f"Unknown tool '{name}'. Available tools: {', '.join(sorted(TOOL_REGISTRY))}",
        }
    try:
        return func(**arguments)
    except TypeError as exc:
        return {
            "found": False,
            "error": f"Invalid arguments for tool '{name}': {exc}",
        }
