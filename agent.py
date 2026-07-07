"""
STEP 2: LangGraph Multi-Agent Career Copilot (100% free - uses Groq)

This is your first real AGENT - it doesn't just answer one question,
it makes a DECISION about what to do next based on the result of a step.

Flow:
    resume_analyzer -> job_matcher -> (decision) -> cover_letter_writer
                                                  -> skill_gap_advisor

If your resume is a strong match for the job -> it writes a cover letter.
If it's a weak match -> it tells you what skills/projects to add instead.

Before running:
1. pip install -r requirements.txt
2. Get a free key at https://console.groq.com/keys
3. export GROQ_API_KEY="your-key-here"
4. Put your resume PDF path in RESUME_PATH below (or pass as input)
5. Run: python agent.py
"""

import os
from typing import TypedDict
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

# Load .env from the SAME folder as this script, no matter where you run it from
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(dotenv_path=env_path)

if not os.environ.get("GROQ_API_KEY"):
    print(f"Could not find GROQ_API_KEY. Looked for .env at: {env_path}")
    print("Check that the file exists there and contains a line like:")
    print("GROQ_API_KEY=gsk_xxxxxxxx")

RESUME_PATH = "data/Ahmed_Awan_CV.pdf"

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)


# 1. STATE: the shared "clipboard" every agent reads from and writes to
class AgentState(TypedDict):
    resume_text: str
    job_description: str
    resume_summary: str
    match_score: int
    match_analysis: str
    final_output: str


# 2. HELPER: extract raw text from the resume PDF
def load_resume_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


# 3. NODE 1: Resume Analyzer agent
def resume_analyzer(state: AgentState) -> dict:
    print("[Resume Analyzer] reading and summarizing your resume...")
    prompt = f"""Read this resume and list, in plain bullet points:
- Top 5 technical skills
- Top 3 strongest projects with one-line impact each

Resume:
{state['resume_text']}
"""
    result = llm.invoke(prompt)
    return {"resume_summary": result.content}


# 4. NODE 2: Job Matcher agent
def job_matcher(state: AgentState) -> dict:
    print("[Job Matcher] comparing resume against the job description...")
    prompt = f"""Compare this resume summary against the job description.

Resume summary:
{state['resume_summary']}

Job description:
{state['job_description']}

Respond in exactly this format:
SCORE: <a number from 0 to 100 representing how strong the match is>
ANALYSIS: <2-3 sentences on matching strengths and 2-3 sentences on gaps>
"""
    result = llm.invoke(prompt).content

    # simple parsing - find the SCORE line
    score = 50
    for line in result.splitlines():
        if line.strip().upper().startswith("SCORE"):
            digits = "".join(ch for ch in line if ch.isdigit())
            if digits:
                score = int(digits[:3])
            break

    return {"match_score": score, "match_analysis": result}


# 5. DECISION FUNCTION: this is the "agentic" part - deciding what happens next
def route_after_match(state: AgentState) -> str:
    if state["match_score"] >= 60:
        print(f"[Decision] Score {state['match_score']} -> strong match, writing cover letter")
        return "cover_letter_writer"
    else:
        print(f"[Decision] Score {state['match_score']} -> weak match, suggesting skill gaps instead")
        return "skill_gap_advisor"


# 6a. NODE 3a: Cover Letter Writer agent (only runs if match is strong)
def cover_letter_writer(state: AgentState) -> dict:
    print("[Cover Letter Writer] drafting a tailored cover letter...")
    prompt = f"""Write a short, confident cover letter (150-200 words) for this job,
based on the resume summary. Highlight the strongest matching points.

Resume summary:
{state['resume_summary']}

Job description:
{state['job_description']}
"""
    result = llm.invoke(prompt)
    return {"final_output": result.content}


# 6b. NODE 3b: Skill Gap Advisor agent (only runs if match is weak)
def skill_gap_advisor(state: AgentState) -> dict:
    print("[Skill Gap Advisor] identifying what to learn/build next...")
    prompt = f"""Based on this gap analysis, give 3 specific, actionable
recommendations: what skills to learn or what project to build to become
a strong match for this job.

Gap analysis:
{state['match_analysis']}
"""
    result = llm.invoke(prompt)
    return {"final_output": result.content}


# 7. BUILD THE GRAPH
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("resume_analyzer", resume_analyzer)
    graph.add_node("job_matcher", job_matcher)
    graph.add_node("cover_letter_writer", cover_letter_writer)
    graph.add_node("skill_gap_advisor", skill_gap_advisor)

    graph.add_edge(START, "resume_analyzer")
    graph.add_edge("resume_analyzer", "job_matcher")

    # this is the conditional edge - the graph BRANCHES based on the result
    graph.add_conditional_edges(
        "job_matcher",
        route_after_match,
        {
            "cover_letter_writer": "cover_letter_writer",
            "skill_gap_advisor": "skill_gap_advisor",
        },
    )

    graph.add_edge("cover_letter_writer", END)
    graph.add_edge("skill_gap_advisor", END)

    return graph.compile()


def main():
    if not os.environ.get("GROQ_API_KEY"):
        print("Warning: GROQ_API_KEY is not set. Get a free key at")
        print("https://console.groq.com/keys, then run:")
        print('  export GROQ_API_KEY="your-key-here"')
        return

    print("Paste the job description, then press Enter twice when done:")
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)
    job_description = "\n".join(lines)

    resume_text = load_resume_text(RESUME_PATH)
    app = build_graph()

    result = app.invoke({
        "resume_text": resume_text,
        "job_description": job_description,
    })

    print("\n===== FINAL OUTPUT =====\n")
    print(result["final_output"])


if __name__ == "__main__":
    main()