# TicketPilot — Support Ticket Triage Agent (Week 1)

**Week 1 milestone for the SkillMe Remote AI Engineer Internship.**  
TicketPilot demonstrates a complete, manual **LLM tool-calling loop** from scratch: instead of guessing answers, the model chooses to call real Python functions backed by structured JSON tool schemas, inspects the tool output, and produces a grounded response.

---

## What Is a Tool Call?

Normally, an LLM can only reply with text predicted from its training data. It cannot check a live database or verify whether order `A123` is actually delivered.

With **tool calling (function calling)**:
1. You send the user's question **plus JSON schemas** describing your Python functions (`name`, `description`, `parameters`).
2. Instead of answering directly, the LLM pauses and emits a structured **tool-call request** (e.g., `lookup_order_status({"order_id": "A123"})`).
3. Your Python glue code reads the function name and arguments, **executes the real Python function locally**, and sends the returned dictionary back (`role="user"` `function_response` part for Gemini, `role="tool"` for Groq).
4. The LLM reads that grounded data — and either **chains another tool call** or writes a **final, accurate natural-language answer**.

```mermaid
flowchart LR
    U["User Ticket\n'What's the status of A123?'"] --> L1["LLM + Tool Schemas"]
    L1 -->|"1. Tool Call Request (JSON)"| P["Python Glue Code\nlookup_order_status('A123')"]
    P -->|"2. Real DB Result (role='tool')"| L2["LLM Final Turn"]
    L2 -->|"3. Tool-Grounded Answer"| A["Final Response\n'In Transit via FedEx'"]
```

---

## Live Demo Screenshots

### 1. Known Order Lookup (`A123` — Single Tool Call)
![TicketPilot live known order lookup A123](screenshots/01_known_order_a123.png)

### 2. Unknown Order (`Z999` — Honest Not-Found, Zero Hallucination)
![TicketPilot live unknown order Z999](screenshots/02_unknown_order_z999.png)

### 3. Stretch Goal: Multi-Step Tool Chaining (`lookup_customer` → `lookup_order_status`)
![TicketPilot live multi-tool chaining](screenshots/03_multi_tool_chaining.png)

---

## Features Built in Week 1

- **Provider flexibility (free tier):** Works with **Google Gemini API** (`google-genai` SDK, default) **or Groq API** (`groq` SDK).
- **Explicit JSON tool schemas (`tools.py`):**
  - `lookup_order_status(order_id: str) -> dict` (6 realistic sample orders: `A123`–`F880`)
  - **Stretch Goal included:** `lookup_customer(email: str) -> dict` (4 sample customers) for multi-step tool chaining (`lookup_customer` → `lookup_order_status`).
- **Transparent CLI (`agent.py`):** Prints the **raw API response** showing the tool-call step clearly, the executed Python function & JSON result, and the final grounded answer using Rich panels.
- **Anti-hallucination handling:** Unknown order IDs (like `Z999`) return `{"found": false, "status": "not found"}` and the model reports that honestly.
- **LinkedIn-ready Web Demo (`web_app.py`):** Zero-extra-dependency local dashboard visualizing the entire 4-step pipeline live (perfect for a 30–60s video or screenshots).
- **Secret hygiene:** `.gitignore` ignores `.env` from commit #1; only `.env.example` is tracked.
- **Automated unit & glue-code tests (`tests/test_agent.py`).**

---

## Project Structure

```text
ticketpilot-week1/
├── .gitignore          # Blocks .env and caches from Git
├── .env.example        # Safe template for your free API key
├── requirements.txt    # google-genai, groq, python-dotenv, rich
├── tools.py            # Python tool functions, mock DB, and JSON schemas
├── agent.py            # Core manual tool-calling CLI (Gemini + Groq)
├── web_app.py          # Lightweight local web server for visual demos
├── static/
│   └── index.html      # Dark-mode interactive trace dashboard
├── tests/
│   └── test_agent.py   # Tests for tools, schemas, and both provider loops
├── LINKEDIN_KIT.md     # Copy-paste LinkedIn post, video script, checklist
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your free API key
Copy `.env.example` to `.env`:
```bash
# Windows PowerShell:
Copy-Item .env.example .env
# macOS / Linux:
# cp .env.example .env
```
Open `.env` and paste **one** free key:
- **Google Gemini (Recommended):** Get a free key at https://aistudio.google.com/apikey and set `GEMINI_API_KEY=...`
- **Groq:** Get a free key at https://console.groq.com/keys, set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...`

> `.env` is already listed in `.gitignore` so your API key is never committed.

### 3. Run the CLI Agent
```bash
# Run all 3 showcase scenarios (known order, unknown order, multi-tool chain)
python agent.py --demo

# Ask a single question
python agent.py "What's the status of order A123?"

# Start interactive chat
python agent.py --interactive

# Optional: switch provider on the fly
python agent.py --provider groq --demo

# Offline preview (no API key yet — clearly labeled simulated LLM decisions)
python agent.py --mock --demo
```

### 4. Launch the Visual Web Demo (Great for LinkedIn!)
```bash
python web_app.py
```
Open `http://127.0.0.1:8080` in your browser. Click any scenario chip to watch:
1. Prompt + Tool Schemas
2. Raw LLM Tool-Call JSON Response
3. Python Function Execution (`role="tool"`)
4. Final Tool-Grounded Answer

### 5. Run Tests
```bash
python -m unittest discover -s tests -v
```

---

## Sample Test Data

| Order ID | Item | Status | Customer Email |
| :--- | :--- | :--- | :--- |
| `A123` | Wireless Noise-Canceling Headphones | In Transit | `priya.sharma@example.com` |
| `B456` | Ergonomic Mechanical Keyboard | Delivered | `daniel.okafor@example.com` |
| `C789` | USB-C 10-in-1 Docking Station | Processing | `sofia.mendez@example.com` |
| `D204` | 4K Webcam with Ring Light | Delayed | `priya.sharma@example.com` |
| `E512` | Adjustable Aluminum Laptop Stand | Cancelled | `liam.chen@example.com` |
| `F880` | Smart Desk Lamp (Warm/Cool LED) | Out for Delivery | `daniel.okafor@example.com` |

---

## Security Verification
Before pushing to GitHub, confirm `.env` is ignored and untracked:
```bash
git status
git ls-files .env   # should print nothing
```

---

Built with Python, `google-genai`, `groq`, `python-dotenv`, and `rich`.  
*SkillMe Remote AI Engineer Internship — Week 1.*
