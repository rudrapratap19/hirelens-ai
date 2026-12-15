"""Node 4: Skeptical Hiring Manager critique and tailored interview questions.

Uses the `reasoning` model tier because evaluating vague claims, spotting
buzzword stuffing, and crafting sharp probe questions require deeper judgment
than structured extraction.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm, invoke_structured
from src.models import HiringManagerCritique, ReviewState

_MAX_INTERVIEW_QUESTIONS = 5

_MANAGER_SYSTEM_PROMPT = """You are a skeptical staff engineer and hiring manager reviewing a candidate for the target Job Description.
Do NOT give generic praise. Be direct, specific, and evidence-grounded:
1. `vague_bullets`: Quote exact weak bullets from the resume that describe duties without clear architecture, scale, or outcomes.
2. `missing_metrics`: Identify claims that lack concrete impact numbers (latency, throughput, users, cost, reliability, or revenue).
3. `red_flags`: Flag buzzword stuffing, unclear ownership, timeline/seniority gaps, or any inconsistencies raised by `github_report` (if provided).
4. `interview_questions`: Write up to 5 sharp, non-generic technical interview questions tailored specifically to probe this candidate's gaps, vague claims, or GitHub findings."""


def hiring_manager_node(state: ReviewState) -> dict[str, object]:
    """LangGraph node producing a skeptical `HiringManagerCritique`."""
    parsed_resume = state.get("parsed_resume")
    if parsed_resume is None:
        raise ValueError("`parsed_resume` is missing; `parse_resume` must run first.")

    match_report = state.get("match_report")
    if match_report is None:
        raise ValueError("`match_report` is missing; `match_jd` must run first.")

    job_description = state.get("job_description", "").strip()
    github_report = state.get("github_report")
    github_section = (
        github_report.model_dump_json(indent=2)
        if github_report is not None
        else "No GitHub verification available."
    )

    critique: HiringManagerCritique = invoke_structured(
        get_llm(tier="reasoning"),
        HiringManagerCritique,
        [
            SystemMessage(content=_MANAGER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Target Job Description:\n{job_description}\n\n"
                    f"Parsed Resume (JSON):\n{parsed_resume.model_dump_json(indent=2)}\n\n"
                    f"JD Match Report (JSON):\n{match_report.model_dump_json(indent=2)}\n\n"
                    f"GitHub Verification (JSON):\n{github_section}"
                )
            ),
        ],
    )

    # Deterministically enforce the 5-question ceiling.
    trimmed_questions = critique.interview_questions[:_MAX_INTERVIEW_QUESTIONS]
    critique = critique.model_copy(update={"interview_questions": trimmed_questions})

    return {"critique": critique}
