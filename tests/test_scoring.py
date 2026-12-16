"""Unit tests for deterministic JD rubric scoring and Day 3 LangGraph nodes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.models import CriterionScore, ExperienceItem, ParsedResume
from src.nodes.match_node import _LLMRubricAssessment, calculate_weighted_score, match_jd_node
from src.nodes.parse_node import parse_resume_node


def test_calculate_weighted_score_all_met() -> None:
    """All met criteria across categories should yield 100.0."""
    criteria = [
        CriterionScore(
            requirement="Python",
            category="must_have",
            status="met",
            evidence="5 yrs Python",
        ),
        CriterionScore(
            requirement="Senior ownership",
            category="seniority",
            status="met",
            evidence="Led 4 engineers",
        ),
        CriterionScore(
            requirement="Docker",
            category="nice_to_have",
            status="met",
            evidence="Docker in prod",
        ),
        CriterionScore(
            requirement="FinTech",
            category="domain",
            status="met",
            evidence="Payments team",
        ),
    ]
    assert calculate_weighted_score(criteria) == 100.0


def test_calculate_weighted_score_normalizes_missing_categories() -> None:
    """If a JD has only must_have and seniority, weights normalize to 100% of active buckets."""
    criteria = [
        # must_have (weight 0.50): avg = (1.0 + 0.0) / 2 = 0.50
        CriterionScore(
            requirement="Python", category="must_have", status="met", evidence="Python"
        ),
        CriterionScore(
            requirement="Kubernetes",
            category="must_have",
            status="missing",
            evidence="None found",
        ),
        # seniority (weight 0.25): avg = 0.50 (partial)
        CriterionScore(
            requirement="5+ yrs", category="seniority", status="partial", evidence="3 yrs"
        ),
    ]
    # Active weight = 0.50 + 0.25 = 0.75; weighted sum = (0.50*0.50 + 0.50*0.25) = 0.375 -> 50.0%
    assert calculate_weighted_score(criteria) == 50.0


def test_calculate_weighted_score_empty_criteria() -> None:
    """Empty criteria list returns 0.0 instead of raising ZeroDivisionError."""
    assert calculate_weighted_score([]) == 0.0


def test_parse_resume_node_preserves_links_and_explicit_github() -> None:
    """Deterministic post-processing keeps PDF links and respects explicit github_username."""
    mock_parsed = ParsedResume(
        candidate_name="Alex Kim",
        skills=["Python", "LangGraph"],
        experience=[
            ExperienceItem(
                company="Acme",
                role="Backend Engineer",
                duration="2023-2025",
                bullets=["Built FastAPI services"],
                tech_stack=["Python", "FastAPI"],
            )
        ],
        links=["https://linkedin.com/in/alexkim"],
        detected_github_username=None,
    )

    fake_structured = MagicMock()
    fake_structured.invoke.return_value = mock_parsed
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with patch("src.nodes.parse_node.get_llm", return_value=fake_llm):
        update = parse_resume_node(
            {
                "raw_resume_text": "Alex Kim\nBuilt FastAPI services",
                "extracted_links": ["https://github.com/alex-from-pdf"],
                "github_username": "alex-override",
            }
        )

    assert update["github_username"] == "alex-override"
    parsed = update["parsed_resume"]
    assert isinstance(parsed, ParsedResume)
    assert "https://github.com/alex-from-pdf" in parsed.links
    assert parsed.detected_github_username == "alex-from-pdf"


def test_match_jd_node_uses_python_score_not_llm_guess() -> None:
    """match_jd_node must compute weighted_score_pct deterministically via Python."""
    sample_resume = ParsedResume(candidate_name="Alex Kim", skills=["Python"])
    fake_assessment = _LLMRubricAssessment(
        criteria=[
            CriterionScore(
                requirement="Python", category="must_have", status="met", evidence="Python"
            ),
            CriterionScore(
                requirement="Go",
                category="must_have",
                status="missing",
                evidence="None found",
            ),
        ],
        summary="Strong Python, missing Go.",
    )

    fake_structured = MagicMock()
    fake_structured.invoke.return_value = fake_assessment
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with patch("src.nodes.match_node.get_llm", return_value=fake_llm):
        update = match_jd_node(
            {
                "parsed_resume": sample_resume,
                "job_description": "Need Python and Go.",
            }
        )

    report = update["match_report"]
    assert report.weighted_score_pct == 50.0
    assert report.summary == "Strong Python, missing Go."


def test_match_jd_node_requires_parsed_resume() -> None:
    """Calling match_jd_node before parse_resume should raise ValueError."""
    with pytest.raises(ValueError, match="parsed_resume"):
        match_jd_node({"job_description": "Python role"})


def test_match_jd_node_rejects_empty_llm_criteria() -> None:
    """If the LLM returns zero criteria, raise ValueError rather than silently scoring 0.0%."""
    fake_structured = MagicMock()
    fake_structured.invoke.return_value = _LLMRubricAssessment(criteria=[], summary="Empty")
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with (
        patch("src.nodes.match_node.get_llm", return_value=fake_llm),
        pytest.raises(ValueError, match="zero rubric criteria"),
    ):
        match_jd_node(
            {
                "parsed_resume": ParsedResume(candidate_name="Alex"),
                "job_description": "Python engineer",
            }
        )
