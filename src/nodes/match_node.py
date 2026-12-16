"""Node 2: Match a `ParsedResume` against a Job Description with deterministic math.

Hybrid Design:
- The LLM grades each individual JD requirement (`met` / `partial` / `missing`)
  and cites exact resume evidence.
- Python (`calculate_weighted_score`) computes the numeric percentage from
  `RUBRIC_WEIGHTS` so scores are reproducible and immune to LLM arithmetic drift.
"""

from __future__ import annotations

from collections import defaultdict

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.config import RUBRIC_WEIGHTS, get_llm, invoke_structured
from src.models import CriterionScore, MatchEvaluation, ReviewState

_STATUS_POINTS: dict[str, float] = {
    "met": 1.0,
    "partial": 0.5,
    "missing": 0.0,
}

_MATCH_SYSTEM_PROMPT = """You are a strict technical recruiter evaluating candidate fit against a Job Description.
Break the Job Description into concrete, testable requirements across these categories:
- `must_have`: Core mandatory technical skills or requirements.
- `seniority`: Years of experience, ownership level, architecture/leadership scope.
- `nice_to_have`: Preferred or bonus skills.
- `domain`: Industry, product, or specialized domain background.

For each requirement:
- Mark `status` as `met` (clear direct evidence), `partial` (related/adjacent evidence), or `missing`.
- Quote or cite concrete evidence from the parsed resume, or write 'None found'.
- Never assume unstated skills."""


class _LLMRubricAssessment(BaseModel):
    """Internal schema returned by the LLM before Python computes the final score."""

    criteria: list[CriterionScore] = Field(
        default_factory=list,
        description="Graded requirements extracted from the Job Description.",
    )
    summary: str = Field(
        description="Concise 2-3 sentence summary of strengths and primary gaps."
    )


def calculate_weighted_score(
    criteria: list[CriterionScore],
    weights: dict[str, float] | None = None,
) -> float:
    """Compute a 0-100 weighted score deterministically from graded criteria.

    If a Job Description does not include requirements in one of the rubric
    categories (e.g., no `domain` criteria), we normalize over the active
    categories so the candidate is not unfairly penalized for absent categories.
    """
    if not criteria:
        return 0.0

    active_weights = weights or RUBRIC_WEIGHTS
    bucket_scores: dict[str, list[float]] = defaultdict(list)

    for item in criteria:
        points = _STATUS_POINTS[item.status]
        bucket_scores[item.category].append(points)

    total_active_weight = sum(active_weights.get(cat, 0.0) for cat in bucket_scores)
    if total_active_weight <= 0.0:
        return 0.0

    weighted_sum = 0.0
    for category, scores in bucket_scores.items():
        category_avg = sum(scores) / len(scores)
        weighted_sum += category_avg * active_weights.get(category, 0.0)

    return round((weighted_sum / total_active_weight) * 100.0, 1)


def match_jd_node(state: ReviewState) -> dict[str, object]:
    """LangGraph node that produces a grounded `MatchEvaluation`."""
    parsed_resume = state.get("parsed_resume")
    if parsed_resume is None:
        raise ValueError("`parsed_resume` is missing; `parse_resume` must run first.")

    job_description = state.get("job_description", "").strip()
    if not job_description:
        raise ValueError("`job_description` is empty; cannot evaluate match.")

    assessment: _LLMRubricAssessment = invoke_structured(
        get_llm(tier="fast"),
        _LLMRubricAssessment,
        [
            SystemMessage(content=_MATCH_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Job Description:\n{job_description}\n\n"
                    f"Parsed Resume (JSON):\n{parsed_resume.model_dump_json(indent=2)}"
                )
            ),
        ],
    )

    if not assessment.criteria:
        raise ValueError(
            "JD matcher returned zero rubric criteria. Ensure the Job Description contains "
            "clear requirements and try again."
        )

    score_pct = calculate_weighted_score(assessment.criteria)
    evaluation = MatchEvaluation(
        criteria=assessment.criteria,
        weighted_score_pct=score_pct,
        summary=assessment.summary,
    )

    return {"match_report": evaluation}
