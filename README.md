# TicketPilot — Multi-Tool Support Ticket Triage Agent (Week 2)

TicketPilot evolves Week 1's single lookup call into a **multi-round support ticket triage agent**. For every incoming ticket in `tickets.json`, the LLM reads the ticket, classifies it, decides which combination of tools to call to gather real context, checks refund eligibility or escalates high-risk tickets to a human, and produces a structured category + drafted reply — guarded by a **5-round safety cap**.

---

## Multi-Round Tool-Calling Loop

Unlike a single-turn function call, TicketPilot runs a loop that keeps sending tool results back to the model until it returns a final non-tool-call JSON message (or hits `max_steps = 5` and logs a `WARNING`):

```mermaid
flowchart TD
    T["Support Ticket\n(id, subject, body, email, order_id)"] --> L["LLM Call (Round r of 5)"]
    L --> D{"Requested tool call(s)?"}
    D -->|"Yes"| E["Execute Python Tool(s)\n& log args + JSON result"]
    E --> C{"r < max_steps (5)?"}
    C -->|"Yes"| L
    C -->|"No (Safety Cap Hit)"| W["Log WARNING & flag\nfor human review"]
    D -->|"No (Final Message)"| O["Structured Output:\ncategory, summary, draft_reply"]
```

---

## Registered Toolset (5 Tools)

All tool schemas are defined once in [tools.py](tools.py) and converted automatically for both **Google Gemini** (`google-genai`) and **Groq** (`groq`):

| Tool | Purpose |
| :--- | :--- |
| `classify_ticket_category(text)` | Keyword-rule classifier returning `billing`, `shipping`, `bug`, or `other` plus matched keywords and confidence. |
| `lookup_order_status(order_id)` | Looks up shipping status, carrier, tracking number, ETA, item, and latest update across 8 mock orders (`A123`–`H905`). |
| `lookup_customer(email)` | Looks up customer profile, tier (`Standard`, `Pro`, `Enterprise`), open tickets, and associated order IDs. |
| `check_refund_eligibility(order_id)` | Evaluates refund policy rules: 30-day window, already-refunded cancelled orders, and final-sale custom items. |
| `escalate_to_human(reason, ticket_id, priority)` | *(Stretch goal)* Logs risky, legal/chargeback, or exception tickets to a human review queue (`ESC-001`, etc.) and tracks escalation rate. |

---

## Dataset (`tickets.json`)

Contains **14 structured support tickets** (`TKT-001` through `TKT-014`) spanning:
- Shipping tracking & ETA lookups (`TKT-001`, `TKT-010`, `TKT-013`)
- Eligible returns & pre-shipment cancellations (`TKT-002`, `TKT-003`)
- Delayed order requiring both status + refund check (`TKT-004`)
- Already-refunded cancelled order & expired 30-day window (`TKT-005`, `TKT-006`)
- Damaged final-sale custom item requiring human escalation (`TKT-007`)
- Unknown order `Z999` anti-hallucination check (`TKT-008`)
- Duplicate charge + chargeback threat (`TKT-011`)
- Website/app bugs — including a multi-topic invoice crash (`TKT-009`, `TKT-012`)
- Non-order partnership inquiry mentioning `"discount"` (`TKT-014`)

---

## Live Evaluation & Prompt Tuning (Before vs. After)

Both runs executed live against **`gemini-3.5-flash-lite`** via `python agent.py --batch`:

| Metric | Baseline (v1 Prompt) | Tuned (v2 Prompt + Tool Description) |
| :--- | :---: | :---: |
| Expected Category Match | `11 / 14` (79%) | **`14 / 14` (100%)** |
| Multi-Tool Tickets (2+ tools) | `14 / 14` | **`12 / 14`** (stopped unnecessary lookups on pure bugs) |
| Escalations (`escalate_to_human`) | `4 / 14` (29%) | **`2 / 14` (14%)** (`TKT-007`, `TKT-011`) |
| Safety Cap Hits | `0` | `0` |

### Key Issues Found & Fixed
1. **Wrong category on refund/cancel tickets (`TKT-002`, `TKT-003`, `TKT-007`):** In v1, the model overrode `classify_ticket_category`'s `billing` result and labeled them `shipping`. Adding an explicit category rubric in `SYSTEM_PROMPT` and clarifying `classify_ticket_category`'s description fixed all three.
2. **Over-claiming actions (`TKT-003`):** v1 wrote *"I've processed that cancellation and refund for you today."* Because TicketPilot's tools are read-only checks, v2 enforces stating eligibility and flagging the team to process the cancellation.
3. **Unnecessary tool call on pure bug (`TKT-012`):** v1 called `lookup_customer` + `lookup_order_status("E512")` for a Safari checkout freeze. v2 skips unrelated order lookups on pure bug reports (1 round total).

Reports are saved in [reports/baseline_run.json](reports/baseline_run.json) and [reports/latest_run.json](reports/latest_run.json).

---

## Safety Cap Verification

Run `python agent.py --safety-test` to verify the loop guard (`max_steps = 5`):
1. Runs a deliberately confusing multi-check ticket (`TKT-LOOP`) against the live model.
2. Runs a deterministic forced-loop probe that keeps requesting `classify_ticket_category`, confirming the loop **stops at round `5 / 5`** and logs:
   ```text
   [WARNING] ticketpilot: [TKT-LOOP] Safety cap reached after 5 tool-call rounds without a final non-tool-call message. Stopping loop to prevent infinite execution.
   ```

Saved report: [reports/safety_test.json](reports/safety_test.json).

---

## Web Dashboard (Dribbble-Inspired Theme)

`web_app.py` serves a zero-extra-dependency light SaaS support desk UI styled after **KL-Webmedia's *FREE - UI Widgets & Components (Smart Design System)*** (`dribbble.com/shots/15249109-FREE-UI-Widgets-Components`), featuring:
- Left vertical sidebar with live category & escalation counters
- Ticket queue cards with avatars, order chips, tool counts, and inline `Triage` / `Re-triage` actions
- Side-by-side drafted reply card & full multi-round tool-call trace timeline
- **Test Custom Ticket**, **Safety Cap Test**, and **Toolset & DB** views

---

## Demo Screenshots (Week 2)

| Queue & Urgent Escalation (`TKT-011`) | Fixed Category & Tool Trace (`TKT-003`) | Safety Cap Verification (`5 / 5`) |
| :---: | :---: | :---: |
| ![Queue & TKT-011](screenshots/w2_01_triage_queue_tkt011.png) | ![TKT-003 trace](screenshots/w2_02_tkt003_trace.png) | ![Safety cap verified](screenshots/w2_03_safety_cap_verified.png) |

---

## Project Structure

```text
ticketpilot-week1/
├── .env.example          # Safe template for Gemini or Groq API key
├── tickets.json          # 14 structured sample support tickets
├── tools.py              # 5 Python tools, mock orders/customers DB, JSON schemas
├── agent.py              # Multi-round loop, logging, safety cap, retry/backoff, CLI
├── web_app.py            # Local HTTP server + JSON API for the dashboard
├── static/index.html     # Smart Design System-inspired triage dashboard
├── reports/              # Saved live baseline, tuned v2, and safety-cap JSON runs
├── tests/test_agent.py   # 11 unit & glue-code tests (no API key required)
├── LINKEDIN_KIT.md       # Clean showcase post caption + demo script
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure .env (never commit .env)
Copy-Item .env.example .env
# Add GEMINI_API_KEY (or GROQ_API_KEY + LLM_PROVIDER=groq)

# 3. Run full 14-ticket live batch triage
python agent.py --batch --save-report reports/latest_run.json

# 4. Verify runaway-loop safety cap
python agent.py --safety-test

# 5. Launch the visual dashboard
python web_app.py
# Open http://127.0.0.1:8080

# 6. Run automated unit tests (offline)
python -m unittest discover -s tests -v
```
