# LinkedIn Launch Kit — TicketPilot (Week 1)

Use this kit to turn your working TicketPilot build into a crisp, recruiter-ready LinkedIn post and submit your SkillMe Week 1 milestone.

---

## 1. Ready-to-Post LinkedIn Caption

> Replace `<YOUR-GITHUB-REPO-URL>` with your pushed GitHub link (or drop it in the first comment as suggested on the SkillMe dashboard).

```text
🚀 Week 1 of my remote AI engineer internship at @SkillMe is done! Here's my milestone for 'TicketPilot: Support Ticket Triage Agent'.

What I did in Week 1:
• Made my first tool-calling LLM request where the model chose which function to run
• Wired a Python function into an LLM agent's tool-calling loop end to end
• Learned how tool schemas and tool responses fit into a real agent request

To make it easy to inspect, I built both a Rich CLI trace and a lightweight web inspector showing every step live:
1️⃣ Prompt + explicit JSON tool schemas
2️⃣ Raw LLM tool-call decision (instead of guessing!)
3️⃣ Local Python execution (lookup_order_status & lookup_customer)
4️⃣ Tool result returned as role="tool" → grounded final answer

Bonus stretch goal: it chains two tools automatically to resolve customer email → order IDs → live shipping status, and honestly reports "not found" on unknown IDs like Z999 instead of hallucinating.

Here's a quick demo of it running 👇
Code on GitHub: https://github.com/saqibishaque/ticketpilot-week1

We're hiring tech interns. Apply for the remote AI engineer internship at SkillMe: https://www.skill-me-intern.in/internships/ai-engineer?utm_source=linkedin&utm_medium=student_post&utm_campaign=week1&utm_content=ai-engineer

#SkillMe #AIInternship #Internship #AIEngineering #BuildInPublic #LearningByDoing #TechInternship
```

---

## 2. Best Option A: 45-Second Demo Video Script (Recommended)

Record your screen with OBS Studio, Windows Game Bar (`Win + G`), or Loom:

1. **0:00–0:08 (Hook):** Show `http://127.0.0.1:8080` running in **LIVE** mode (with your real API key in `.env`).
2. **0:08–0:20 (Known Order):** Click **Known Order Lookup (`A123`)**. Point out the yellow **Raw LLM Tool-Call Response** card → purple **Python Execution** card → green **Final Tool-Grounded Answer**.
3. **0:20–0:32 (Anti-Hallucination):** Click **Unknown Order (`Z999`)**. Show the Python tool returning `{"found": false, "status": "not found"}` and the model honestly reporting it without inventing tracking info.
4. **0:32–0:45 (Stretch Goal — Tool Chaining):** Click **Customer → Order Chaining (`priya.sharma@example.com`)**. Show Step 1 calling `lookup_customer` and Step 2 automatically chaining `lookup_order_status` for both `A123` and `D204`!

---

## 3. Best Option B: 3 High-Impact Screenshots

If you prefer screenshots over video, capture these 3:
1. **Screenshot 1 (Hero):** Web UI (`python web_app.py`) after clicking **Customer → Order Chaining** — shows the chat answer on the left and the 4-stage live trace on the right.
2. **Screenshot 2 (Honest Not-Found):** Web UI or CLI showing order `Z999` returning `"not found"` and the model refusing to hallucinate.
3. **Screenshot 3 (Real Raw Tool Call):** Terminal running `python agent.py "What's the status of order A123?"` showing the yellow Rich panel with the raw API JSON tool-call response before the green final answer.

---

## 4. Final Submission Checklist

- [ ] Add your real free API key to `.env` (Gemini or Groq).
- [ ] Run `python agent.py --demo` and verify live API responses (mode shows **LIVE API**, not preview).
- [ ] Run `python web_app.py` and record your 30–60s video or take 2–3 screenshots **in LIVE mode**.
- [ ] Verify `.env` is **not** in Git (`git ls-files .env` returns empty).
- [ ] Create a public GitHub repo named `ticketpilot-week1` and push your code.
- [ ] Publish your LinkedIn post tagging **@SkillMe**, attaching your demo video/screenshots, and including your GitHub link (in the post or first comment).
- [ ] Click **⋯ → Copy link to post** on LinkedIn, paste it into step **3. Submit your post link** on the SkillMe dashboard, and click **Submit for Review**.
