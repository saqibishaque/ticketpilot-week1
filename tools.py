"""
TicketPilot — Tool Definitions & Mock Support Database (Week 2)
===============================================================
Defines the Python functions the LLM triage agent can call, along with
explicit provider-neutral JSON schemas describing their names, purposes,
and parameters.

Toolset:
  1. lookup_order_status(order_id)        — shipping/delivery status lookup
  2. lookup_customer(email)               — customer profile & order IDs
  3. classify_ticket_category(text)       — keyword-based category classifier
  4. check_refund_eligibility(order_id)   — refund policy & eligibility check
  5. escalate_to_human(reason, ...)       — stretch goal: human handoff queue
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Simulated support database (8 orders + 6 customers)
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
        "order_date": "2026-12-20",
        "delivered_date": None,
        "days_since_purchase": 6,
        "days_since_delivery": None,
        "final_sale": False,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": True,
        "refund_reason": "Within the 30-day window (6 days since purchase). Eligible for return/refund upon delivery or carrier intercept request.",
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
        "order_date": "2026-12-17",
        "delivered_date": "2026-12-22",
        "days_since_purchase": 9,
        "days_since_delivery": 4,
        "final_sale": False,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": True,
        "refund_reason": "Delivered 4 days ago — well within our 30-day return and full-refund window.",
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
        "order_date": "2026-12-25",
        "delivered_date": None,
        "days_since_purchase": 1,
        "days_since_delivery": None,
        "final_sale": False,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": True,
        "refund_reason": "Order has not shipped yet — eligible for immediate cancellation and full refund.",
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
        "order_date": "2026-12-12",
        "delivered_date": None,
        "days_since_purchase": 14,
        "days_since_delivery": None,
        "final_sale": False,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": True,
        "refund_reason": "Delayed past original SLA — eligible for a full refund or priority replacement shipment.",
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
        "order_date": "2026-12-18",
        "delivered_date": None,
        "days_since_purchase": 8,
        "days_since_delivery": None,
        "final_sale": False,
        "refund_already_issued": True,
        "return_window_days": 30,
        "refund_eligible": False,
        "refund_reason": "Order is already cancelled and a refund of $49.00 has already been issued (allow 3-5 business days to post).",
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
        "order_date": "2026-12-23",
        "delivered_date": None,
        "days_since_purchase": 3,
        "days_since_delivery": None,
        "final_sale": False,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": True,
        "refund_reason": "Within the 30-day window. Eligible for return/refund after delivery or by refusing delivery.",
    },
    "G310": {
        "order_id": "G310",
        "customer_email": "maya.lin@example.com",
        "item": "Studio Monitor Speakers (Pair)",
        "total_usd": 249.00,
        "status": "Delivered",
        "carrier": "FedEx",
        "tracking_number": "FX-3098-4410",
        "eta": "2026-11-10",
        "last_update": "Delivered to mailroom — signed by M. Lin",
        "order_date": "2026-11-05",
        "delivered_date": "2026-11-10",
        "days_since_purchase": 51,
        "days_since_delivery": 46,
        "final_sale": False,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": False,
        "refund_reason": "Outside the 30-day return window (delivered 46 days ago). Standard refund is not available; warranty exchange may apply.",
    },
    "H905": {
        "order_id": "H905",
        "customer_email": "omar.hassan@example.com",
        "item": "Custom Engraved Desk Mat",
        "total_usd": 35.00,
        "status": "Delivered",
        "carrier": "USPS",
        "tracking_number": "9400-1118-9922-0417",
        "eta": "2026-12-20",
        "last_update": "Delivered to mailbox",
        "order_date": "2026-12-14",
        "delivered_date": "2026-12-20",
        "days_since_purchase": 12,
        "days_since_delivery": 6,
        "final_sale": True,
        "refund_already_issued": False,
        "return_window_days": 30,
        "refund_eligible": False,
        "refund_reason": "Custom engraved items are final sale and non-refundable unless damaged or misprinted on arrival (requires human review with photo).",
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
    "maya.lin@example.com": {
        "name": "Maya Lin",
        "email": "maya.lin@example.com",
        "tier": "Pro",
        "open_tickets": 1,
        "order_ids": ["G310"],
        "preferred_contact": "Email",
    },
    "omar.hassan@example.com": {
        "name": "Omar Hassan",
        "email": "omar.hassan@example.com",
        "tier": "Standard",
        "open_tickets": 0,
        "order_ids": ["H905"],
        "preferred_contact": "Email",
    },
}

# In-memory escalation log for tracking stretch-goal usage across runs
ESCALATION_LOG: list[dict[str, Any]] = []


def reset_escalation_log() -> None:
    """Clear the escalation tracker (useful between batch runs or tests)."""
    ESCALATION_LOG.clear()


def get_escalation_log() -> list[dict[str, Any]]:
    """Return a copy of all logged human escalations."""
    return list(ESCALATION_LOG)


# ---------------------------------------------------------------------------
# Keyword rule table for classify_ticket_category
# ---------------------------------------------------------------------------
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "billing": [
        "refund",
        "charge",
        "charged",
        "chargeback",
        "invoice",
        "receipt",
        "payment",
        "billing",
        "credit card",
        "double charge",
        "duplicate charge",
        "overcharged",
        "subscription",
        "cancel",
        "cancelled",
        "money back",
        "promo code",
        "discount",
    ],
    "shipping": [
        "shipping",
        "shipment",
        "delivery",
        "deliver",
        "delivered",
        "package",
        "parcel",
        "tracking",
        "track",
        "carrier",
        "fedex",
        "ups",
        "dhl",
        "usps",
        "eta",
        "late",
        "delayed",
        "lost",
        "in transit",
        "where is my order",
        "arrived",
        "porch",
        "address",
    ],
    "bug": [
        "bug",
        "crash",
        "crashes",
        "crashing",
        "error",
        "broken",
        "glitch",
        "freeze",
        "frozen",
        "500",
        "404",
        "login",
        "sign in",
        "password reset",
        "app",
        "website",
        "checkout button",
        "not working",
        "won't load",
        "fails",
        "defect",
        "flicker",
    ],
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
    return {
        "found": True,
        "order_id": order["order_id"],
        "customer_email": order["customer_email"],
        "item": order["item"],
        "total_usd": order["total_usd"],
        "status": order["status"],
        "carrier": order["carrier"],
        "tracking_number": order["tracking_number"],
        "eta": order["eta"],
        "last_update": order["last_update"],
    }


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


def classify_ticket_category(text: str) -> dict[str, Any]:
    """
    Classify a support ticket into 'billing', 'shipping', 'bug', or 'other'
    using simple keyword matching rules.
    """
    lowered = str(text or "").lower()
    matched: dict[str, list[str]] = {}
    scores: dict[str, int] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in lowered]
        matched[category] = hits
        scores[category] = len(hits)

    best_category = "other"
    best_score = 0
    for category in ("bug", "billing", "shipping"):
        if scores[category] > best_score:
            best_score = scores[category]
            best_category = category

    if best_score >= 2:
        confidence = "high"
    elif best_score == 1:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "category": best_category,
        "confidence": confidence,
        "matched_keywords": matched.get(best_category, []),
        "all_scores": scores,
        "note": (
            "Keyword rule match only. For multi-topic tickets (e.g., an app crash "
            "while viewing an invoice), consider the customer's root problem."
        ),
    }


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check whether an order is eligible for a refund under TicketPilot policy."""
    normalized_id = str(order_id).strip().upper()
    order = ORDERS.get(normalized_id)
    if not order:
        return {
            "found": False,
            "order_id": normalized_id,
            "eligible": False,
            "refund_status": "not found",
            "reason": f"Cannot verify refund eligibility: no order found with ID '{normalized_id}'.",
        }

    if order["refund_already_issued"]:
        refund_status = "already_issued"
    elif order["refund_eligible"]:
        refund_status = "eligible"
    else:
        refund_status = "ineligible"

    days_elapsed = (
        order["days_since_delivery"]
        if order["days_since_delivery"] is not None
        else order["days_since_purchase"]
    )
    elapsed_basis = "delivery" if order["days_since_delivery"] is not None else "purchase"

    return {
        "found": True,
        "order_id": order["order_id"],
        "item": order["item"],
        "order_status": order["status"],
        "amount_usd": order["total_usd"],
        "eligible": bool(order["refund_eligible"]),
        "refund_status": refund_status,
        "final_sale": bool(order["final_sale"]),
        "return_window_days": order["return_window_days"],
        "days_elapsed": days_elapsed,
        "elapsed_basis": elapsed_basis,
        "reason": order["refund_reason"],
    }


def escalate_to_human(
    reason: str,
    ticket_id: str = "",
    priority: str = "normal",
) -> dict[str, Any]:
    """Escalate a ticket to a human support specialist and log the handoff."""
    norm_priority = str(priority or "normal").strip().lower()
    if norm_priority not in {"low", "normal", "high", "urgent"}:
        norm_priority = "normal"

    queue = "tier-2-urgent" if norm_priority in {"high", "urgent"} else "human-review"
    escalation_id = f"ESC-{len(ESCALATION_LOG) + 1:03d}"
    record = {
        "escalation_id": escalation_id,
        "ticket_id": str(ticket_id or "UNSPECIFIED").strip(),
        "priority": norm_priority,
        "queue": queue,
        "reason": str(reason or "Requires human review").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ESCALATION_LOG.append(record)
    return {
        "escalated": True,
        **record,
        "message": (
            f"Ticket escalated to {queue} ({norm_priority} priority) as {escalation_id}. "
            "A specialist will follow up with the customer."
        ),
    }


# Registry mapping tool names -> Python callables
TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}


# ---------------------------------------------------------------------------
# Explicit JSON tool schemas (provider-neutral source of truth)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "classify_ticket_category",
        "description": (
            "Classify a support ticket's subject and body into one of four categories: "
            "'billing' (refunds, returns for refund, cancellations, charges, invoices), "
            "'shipping' (tracking, ETA, delivery updates), 'bug' (crashes, errors, broken UI), "
            "or 'other' (partnerships/general inquiries) using keyword rules. "
            "Call this early when triaging any incoming support ticket; override only when "
            "a keyword causes an obvious mismatch (e.g., an app crash mentioning 'invoice' is 'bug', "
            "or a partnership inquiry mentioning 'discount' is 'other')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Combined ticket subject and body text to classify.",
                }
            },
            "required": ["text"],
        },
    },
    {
        "name": "lookup_order_status",
        "description": (
            "Look up the current shipping status, carrier, tracking number, ETA, "
            "item, total amount, and latest delivery update of an order by its ID (e.g., A123)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The unique order identifier, such as 'A123' or 'D204'.",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "lookup_customer",
        "description": (
            "Look up a customer's profile, membership tier (Standard, Pro, Enterprise), "
            "open ticket count, preferred contact channel, and associated order IDs by email."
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
    {
        "name": "check_refund_eligibility",
        "description": (
            "Check whether an order is eligible for a refund or cancellation under policy "
            "(30-day window, already-refunded status, final-sale custom items). "
            "Always call this alongside lookup_order_status whenever a customer mentions a "
            "refund, return, cancellation, or duplicate charge tied to an order."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID to evaluate for refund eligibility (e.g., 'B456' or 'G310').",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": (
            "Escalate a ticket to a human support specialist when the agent cannot safely "
            "resolve it automatically (e.g., legal/chargeback threats, damaged final-sale "
            "items, security/privacy incidents, Enterprise account blockers, or ambiguous "
            "tickets with low confidence)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Short, specific explanation of why human review is needed.",
                },
                "ticket_id": {
                    "type": "string",
                    "description": "Optional ticket ID being escalated, such as 'TKT-012'.",
                },
                "priority": {
                    "type": "string",
                    "description": "Escalation urgency: 'low', 'normal', 'high', or 'urgent'.",
                },
            },
            "required": ["reason"],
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
