# Step 2 — LangGraph Multi-Agent Career Copilot (Free)

This is your first real **agent**. Unlike Step 1 (just answering questions),
this one makes a decision — it branches to a different agent depending on
the result of the previous step. That branching is what makes it "agentic."

## What's happening (in simple words)

1. **Resume Analyzer agent** reads your CV and pulls out key skills + projects
2. **Job Matcher agent** compares that against a job description you paste in,
   and gives a match score (0-100)
3. **Decision point** — the graph looks at the score:
   - Score 60+  -> goes to **Cover Letter Writer agent**
   - Score below 60 -> goes to **Skill Gap Advisor agent** instead
4. You get one final output depending on which path was taken

## How to run it (100% free)

1. ```
   pip install -r requirements.txt
   ```
2. Get a free Groq key at https://console.groq.com/keys, then:
   ```
   export GROQ_API_KEY="your-key-here"
   ```
3. Open `agent.py` and check `RESUME_PATH` points to your CV.
4. Run:
   ```
   python agent.py
   ```
5. Paste a real job description (like the AI Engineer one you found),
   press Enter on an empty line, and watch the agents run in order in
   your terminal.

## Why this matters for your CV

This single script demonstrates:
- **State management** (the `AgentState` dict carried through every node)
- **Multi-step agent orchestration** (LangGraph nodes and edges)
- **Conditional branching / decision-making** (the core "agentic" behavior)
- **Real-world use case** (career/job matching, not a toy example)

## What's next (Step 3 preview)
- Add a **human approval node** before the cover letter is finalized
- Add a **loop-back**: if the match score is borderline, ask a follow-up
  question instead of immediately deciding
- Deploy this with FastAPI so it's a real running service (covers the
  "cloud platform" requirement from your target job description)
