# TicketPilot — Week 2 LinkedIn Post Kit

## Ready-to-Post Caption

```text
Week 2 of my remote AI engineer internship at @SkillMe is done! Here's my milestone for TicketPilot: Support Ticket Triage Agent.

This week I upgraded Week 1's single tool-call script into a multi-round triage agent that gathers real context before drafting a reply:

• Designed a 5-tool workflow: classify_ticket_category, lookup_order_status, lookup_customer, check_refund_eligibility, and escalate_to_human
• Built a multi-round tool-calling loop with per-call argument/result logging and a 5-round safety cap to stop runaway loops
• Ran live evaluations across 14 sample tickets (Gemini 3.5 Flash-Lite), caught misclassifications on refund/cancellation tickets plus an over-claiming reply, and tightened the system prompt + tool descriptions — lifting accuracy from 11/14 (79%) to 14/14 (100%)
• Verified escalation handling on chargeback threats and damaged final-sale items (2/14 escalated) and confirmed the safety cap halts forced loops at round 5/5 with a logged warning
• Built a clean SaaS triage dashboard to inspect every ticket, tool-call round, and drafted reply side by side

GitHub: https://github.com/saqibishaque/ticketpilot-week1

#SkillMe #AIEngineering #AIAgents #LLM #Python #ToolCalling #BuildInPublic #SoftwareEngineering
```

## 45-Second Demo Video Script

1. **0:00–0:08:** Open `http://127.0.0.1:8080` showing the TicketPilot queue populated with live `14/14` results, KPI cards, and sidebar counters.
2. **0:08–0:20:** Click `TKT-011` (chargeback threat) to show all 5 tools called (`classify`, `lookup_customer`, `lookup_order_status`, `check_refund_eligibility`, `escalate_to_human`) and the drafted reply.
3. **0:20–0:32:** Switch to `TKT-003` (cancel order `C789`) and highlight the fixed `billing` category + safe read-only reply.
4. **0:32–0:45:** Click **Safety Cap Test** and run the verification, showing the forced runaway loop halting cleanly at round `5 / 5` with a warning banner.
