"""Node 5: Rewrite Coach converting weak resume bullets into truthful XYZ format.

Why separate rewriting from critique?
- The Hiring Manager identifies *what* is weak and why.
- The Rewrite Coach focuses purely on transforming those bullets into Google XYZ
  format ('Accomplished [X] as measured by [Y], by doing [Z]') while using
  explicit placeholders instead of fabricating metrics.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm, invoke_structured
from src.models import ParsedResume, ReviewState, RewritePlan

_MAX_BULLETS_TO_REWRITE = 6

_REWRITE_SYSTEM_PROMPT = """You are an expert technical resume coach.
Rewrite weak resume bullets into Google XYZ format:
"Accomplished [X] as measured by [Y], by doing [Z]."

STRICT TRUTHFULNESS RULES:
- NEVER invent numbers, percentages, dollar amounts, latencies, or user counts not present in the original resume.
- Whenever a metric is missing from the original resume, insert clear bracketed placeholders such as [X%], [N users], [T ms], or [$K saved].
- For each rewrite, include a short `missing_info_prompt` asking the candidate for the real metric needed to replace the placeholder."""


def _collect_target_bullets(state: ReviewState, parsed_resume: ParsedResume) -> list[str]:
    """Select weak bullets from critique first, falling back to experience/project bullets."""
    critique = state.get("critique")
    candidates: list[str] = []
    if critique and critique.vague_bullets:
        candidates.extend(critique.vague_bullets)
    else:
        for exp in parsed_resume.experience:
            candidates.extend(exp.bullets)
        if not candidates:
            candidates.extend(parsed_resume.projects)

    seen: set[str] = set()
    unique: list[str] = []
    for bullet in candidates:
        cleaned = bullet.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique[:_MAX_BULLETS_TO_REWRITE]


def rewrite_coach_node(state: ReviewState) -> dict[str, object]:
    """LangGraph node producing XYZ-format `BulletRewrite` suggestions."""
    parsed_resume = state.get("parsed_resume")
    if parsed_resume is None:
        raise ValueError("`parsed_resume` is missing; `parse_resume` must run first.")

    attempts = state.get("rewrite_attempts", 0)
    target_bullets = _collect_target_bullets(state, parsed_resume)

    if not target_bullets:
        return {
            "rewrites": [],
            "rewrite_attempts": attempts + 1,
        }

    feedback = (state.get("guardrail_feedback") or "").strip()
    feedback_section = (
        f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION:\n{feedback}\n"
        "Fix the rewrites so ZERO ungrounded numbers appear outside [brackets]."
        if feedback
        else ""
    )

    bullets_block = "\n".join(f"- {b}" for b in target_bullets)
    plan: RewritePlan = invoke_structured(
        get_llm(tier="reasoning"),
        RewritePlan,
        [
            SystemMessage(content=_REWRITE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Candidate Resume Context (JSON):\n{parsed_resume.model_dump_json(indent=2)}\n\n"
                    f"Bullets to Rewrite:\n{bullets_block}"
                    f"{feedback_section}"
                )
            ),
        ],
    )

    return {
        "rewrites": plan.rewrites,
        "rewrite_attempts": attempts + 1,
    }
