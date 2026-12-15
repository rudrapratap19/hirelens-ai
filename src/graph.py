"""Full LangGraph `StateGraph` wiring and runner entry points.

Graph topology:
    START -> parse_resume
        |-> match_jd ----------------------> hiring_manager
        |-> (has github?)
              |-- Yes -> inspect_github ---> hiring_manager
              |-- No  -> skip_github ------> hiring_manager
    hiring_manager -> rewrite_coach -> guardrail_check
        |-- fake numbers & attempts < MAX_REWRITE_RETRIES -> rewrite_coach
        |-- clean OR max attempts reached -----------------> compile_report -> END
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langgraph.graph import END, START, StateGraph

from src.models import ReviewState
from src.nodes.compile_node import compile_report_node
from src.nodes.github_node import inspect_github_node
from src.nodes.guardrail import guardrail_check_node, route_after_guardrail
from src.nodes.manager_node import hiring_manager_node
from src.nodes.match_node import match_jd_node
from src.nodes.parse_node import parse_resume_node
from src.nodes.rewrite_node import rewrite_coach_node
from src.tools.pdf_parser import parse_resume_pdf


def skip_github_node(state: ReviewState) -> dict[str, object]:
    """Symmetric no-op branch when no GitHub handle is provided or detected."""
    return {"github_report": None}


def route_github(state: ReviewState) -> Literal["inspect_github", "skip_github"]:
    """Route to GitHub verification only when a non-empty username exists."""
    username = (state.get("github_username") or "").strip()
    return "inspect_github" if username else "skip_github"


def build_review_graph():
    """Compile and return the HireLens AI LangGraph workflow."""
    builder = StateGraph(ReviewState)

    builder.add_node("parse_resume", parse_resume_node)
    builder.add_node("match_jd", match_jd_node)
    builder.add_node("inspect_github", inspect_github_node)
    builder.add_node("skip_github", skip_github_node)
    builder.add_node("hiring_manager", hiring_manager_node)
    builder.add_node("rewrite_coach", rewrite_coach_node)
    builder.add_node("guardrail_check", guardrail_check_node)
    builder.add_node("compile_report", compile_report_node)

    # Step 1: Parse raw resume text + links
    builder.add_edge(START, "parse_resume")

    # Step 2 (Parallel superstep): JD matching + conditional GitHub verification
    builder.add_edge("parse_resume", "match_jd")
    builder.add_conditional_edges(
        "parse_resume",
        route_github,
        {
            "inspect_github": "inspect_github",
            "skip_github": "skip_github",
        },
    )

    # Step 3 (Symmetric fan-in): Hiring manager waits for both parallel branches
    builder.add_edge("match_jd", "hiring_manager")
    builder.add_edge("inspect_github", "hiring_manager")
    builder.add_edge("skip_github", "hiring_manager")

    # Step 4 & 5: Critique -> Rewrite <-> Guardrail -> Compile
    builder.add_edge("hiring_manager", "rewrite_coach")
    builder.add_edge("rewrite_coach", "guardrail_check")
    builder.add_conditional_edges(
        "guardrail_check",
        route_after_guardrail,
        {
            "rewrite_coach": "rewrite_coach",
            "compile_report": "compile_report",
        },
    )
    builder.add_edge("compile_report", END)

    return builder.compile()


def run_review(
    resume_text: str,
    job_description: str,
    extracted_links: list[str] | None = None,
    github_username: str | None = None,
) -> ReviewState:
    """Execute the full HireLens AI pipeline on raw resume text."""
    graph = build_review_graph()
    initial_state: ReviewState = {
        "raw_resume_text": resume_text,
        "extracted_links": extracted_links or [],
        "job_description": job_description,
        "github_username": github_username,
        "rewrite_attempts": 0,
    }
    return graph.invoke(initial_state)


def run_review_from_pdf(
    pdf_source: str | Path | bytes,
    job_description: str,
    github_username: str | None = None,
) -> ReviewState:
    """Parse a PDF resume and run the full HireLens AI LangGraph pipeline."""
    extracted = parse_resume_pdf(pdf_source)
    resolved_github = (github_username or "").strip() or extracted.detected_github_username
    return run_review(
        resume_text=extracted.raw_text,
        job_description=job_description,
        extracted_links=extracted.extracted_links,
        github_username=resolved_github,
    )
