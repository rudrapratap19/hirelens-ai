"""Unit and integration tests for guardrail logic and the full LangGraph StateGraph."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.graph import run_review
from src.models import (
    BulletRewrite,
    CriterionScore,
    ExperienceItem,
    GitHubVerification,
    HiringManagerCritique,
    ParsedResume,
    RewritePlan,
)
from src.nodes.guardrail import find_ungrounded_numbers, guardrail_check_node
from src.nodes.match_node import _LLMRubricAssessment


def test_find_ungrounded_numbers_allows_baseline_and_placeholders() -> None:
    """Original resume numbers, [bracketed] placeholders, and tech names (S3) should pass."""
    baseline = "Reduced API latency by 35% across 4 services serving 10,000 daily users."
    rewrite = (
        "Accomplished a 35% latency reduction across 4 S3-backed services for 10000 users "
        "with OAuth2 and cut costs by [X%], by redesigning [10-20%] of endpoints."
    )
    assert find_ungrounded_numbers(rewrite, baseline) == []


def test_find_ungrounded_numbers_catches_fabricated_metrics() -> None:
    """Invented numbers not present in the original resume must be flagged."""
    baseline = "Built FastAPI backend services for internal tools."
    rewrite = "Accomplished a 40% latency drop for 5000 users by rewriting 3 endpoints."
    assert find_ungrounded_numbers(rewrite, baseline) == ["3", "40%", "5000"]


def test_guardrail_check_node_clears_feedback_when_clean() -> None:
    """Passing guardrail resets guardrail_feedback to None."""
    result = guardrail_check_node(
        {
            "raw_resume_text": "Improved throughput by 2x.",
            "rewrites": [
                BulletRewrite(
                    original_bullet="Improved throughput.",
                    rewritten_xyz="Accomplished 2x throughput as measured by [N req/s], by caching.",
                    missing_info_prompt="What was the req/s?",
                )
            ],
        }
    )
    assert result["guardrail_passed"] is True
    assert result["guardrail_feedback"] is None


def _make_mock_llm_for_plan(
    parsed: ParsedResume,
    assessment: _LLMRubricAssessment,
    github_verif: GitHubVerification | None,
    critique: HiringManagerCritique,
    rewrite_plans: list[RewritePlan],
):
    """Build a schema-aware mock LLM so each node receives its expected Pydantic object."""
    rewrite_iter = iter(rewrite_plans)

    def _with_structured_output(schema):
        runner = MagicMock()
        if schema is ParsedResume:
            runner.invoke.return_value = parsed
        elif schema is _LLMRubricAssessment:
            runner.invoke.return_value = assessment
        elif schema is GitHubVerification:
            runner.invoke.return_value = github_verif
        elif schema is HiringManagerCritique:
            runner.invoke.return_value = critique
        elif schema is RewritePlan:
            runner.invoke.side_effect = lambda *_args, **_kwargs: next(rewrite_iter)
        return runner

    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = _with_structured_output
    return mock_llm


def test_full_graph_with_github_and_guardrail_retry_loop() -> None:
    """Verifies parallel fan-in, GitHub branch, guardrail retry loop, and Markdown output."""
    parsed = ParsedResume(
        candidate_name="Jordan Patel",
        skills=["Python", "FastAPI"],
        experience=[
            ExperienceItem(
                company="CloudCo",
                role="Backend Engineer",
                duration="2023-2025",
                bullets=["Built FastAPI services for analytics"],
                tech_stack=["Python", "FastAPI"],
            )
        ],
        links=["https://github.com/jordanp"],
        detected_github_username="jordanp",
    )
    assessment = _LLMRubricAssessment(
        criteria=[
            CriterionScore(
                requirement="Python", category="must_have", status="met", evidence="Python"
            ),
            CriterionScore(
                requirement="Kubernetes",
                category="must_have",
                status="missing",
                evidence="None found",
            ),
        ],
        summary="Good Python base, missing Kubernetes.",
    )
    github_verif = GitHubVerification(
        username="wrong",
        analyzed_repos=["other/repo"],
        verified_skills=["Python", "FastAPI"],
        undersold_projects=["jordanp/async-queue: tested job runner"],
        inconsistencies=[],
    )
    critique = HiringManagerCritique(
        vague_bullets=["Built FastAPI services for analytics"],
        missing_metrics=["No latency or scale numbers provided"],
        red_flags=[],
        interview_questions=[f"Question {i}" for i in range(1, 8)],  # 7 -> trimmed to 5
    )

    # Attempt 1 invents "45%", triggering guardrail retry; Attempt 2 uses "[X%]".
    attempt_1 = RewritePlan(
        rewrites=[
            BulletRewrite(
                original_bullet="Built FastAPI services for analytics",
                rewritten_xyz="Cut analytics latency by 45% by building FastAPI services.",
                missing_info_prompt="What was the real latency drop?",
            )
        ]
    )
    attempt_2 = RewritePlan(
        rewrites=[
            BulletRewrite(
                original_bullet="Built FastAPI services for analytics",
                rewritten_xyz=(
                    "Accomplished [X%] faster analytics queries as measured by [T ms] latency, "
                    "by building FastAPI services."
                ),
                missing_info_prompt="What were the real percentage and latency?",
            )
        ]
    )

    mock_llm = _make_mock_llm_for_plan(
        parsed=parsed,
        assessment=assessment,
        github_verif=github_verif,
        critique=critique,
        rewrite_plans=[attempt_1, attempt_2],
    )

    with (
        patch("src.nodes.parse_node.get_llm", return_value=mock_llm),
        patch("src.nodes.match_node.get_llm", return_value=mock_llm),
        patch("src.nodes.github_node.get_llm", return_value=mock_llm),
        patch("src.nodes.manager_node.get_llm", return_value=mock_llm),
        patch("src.nodes.rewrite_node.get_llm", return_value=mock_llm),
        patch("src.nodes.github_node.fetch_github_snapshot") as mock_fetch,
    ):
        mock_fetch.return_value.username = "jordanp"
        mock_fetch.return_value.error = None
        mock_repo = MagicMock()
        mock_repo.name = "jordanp/async-queue"
        mock_fetch.return_value.repos = [mock_repo]

        final_state = run_review(
            resume_text="Jordan Patel\nBuilt FastAPI services for analytics",
            job_description="Need Python, FastAPI, and Kubernetes.",
            extracted_links=["https://github.com/jordanp"],
        )

    assert final_state["match_report"].weighted_score_pct == 50.0
    assert final_state["github_report"].username == "jordanp"
    assert final_state["github_report"].analyzed_repos == ["jordanp/async-queue"]
    assert len(final_state["critique"].interview_questions) == 5
    assert final_state["rewrite_attempts"] == 2
    assert final_state["guardrail_passed"] is True
    assert "# HireLens AI Report: Jordan Patel" in final_state["final_markdown"]
    assert "`jordanp/async-queue`" in final_state["final_markdown"]


def test_full_graph_skips_github_when_absent() -> None:
    """When no GitHub link exists, skip_github runs and github_report stays None."""
    parsed = ParsedResume(
        candidate_name="Taylor Morgan",
        skills=["Python"],
        experience=[
            ExperienceItem(
                company="DataInc",
                role="Engineer",
                duration="2024",
                bullets=["Maintained ETL scripts"],
                tech_stack=["Python"],
            )
        ],
    )
    assessment = _LLMRubricAssessment(
        criteria=[
            CriterionScore(
                requirement="Python", category="must_have", status="met", evidence="Python"
            )
        ],
        summary="Meets Python requirement.",
    )
    critique = HiringManagerCritique(
        vague_bullets=["Maintained ETL scripts"],
        missing_metrics=["Missing pipeline volume"],
        red_flags=[],
        interview_questions=["How did you handle ETL failures?"],
    )
    plan = RewritePlan(
        rewrites=[
            BulletRewrite(
                original_bullet="Maintained ETL scripts",
                rewritten_xyz="Processed [N] records daily as measured by [X%] SLA, via Python ETL.",
                missing_info_prompt="How many daily records and what SLA?",
            )
        ]
    )

    mock_llm = _make_mock_llm_for_plan(
        parsed=parsed,
        assessment=assessment,
        github_verif=None,
        critique=critique,
        rewrite_plans=[plan],
    )

    with (
        patch("src.nodes.parse_node.get_llm", return_value=mock_llm),
        patch("src.nodes.match_node.get_llm", return_value=mock_llm),
        patch("src.nodes.manager_node.get_llm", return_value=mock_llm),
        patch("src.nodes.rewrite_node.get_llm", return_value=mock_llm),
    ):
        final_state = run_review(
            resume_text="Taylor Morgan\nMaintained ETL scripts",
            job_description="Need Python engineer.",
        )

    assert final_state["github_report"] is None
    assert final_state["match_report"].weighted_score_pct == 100.0
    assert final_state["rewrite_attempts"] == 1
    assert final_state["guardrail_passed"] is True
    assert "No GitHub profile was provided or detected" in final_state["final_markdown"]


def test_contextvar_propagates_across_parallel_langgraph_nodes() -> None:
    """Visitor API key ContextVar must reach both parallel match_jd and inspect_github nodes."""
    from src.config import override_google_api_key
    from src.graph import build_review_graph

    observed_keys: dict[str, str | None] = {}

    def _capture_key(node_name: str, mock_llm: MagicMock):
        def _factory(*_args, **_kwargs):
            observed_keys[node_name] = override_google_api_key.get()
            return mock_llm

        return _factory

    parsed = ParsedResume(
        candidate_name="Sam Lee",
        skills=["Python"],
        detected_github_username="samlee",
    )
    assessment = _LLMRubricAssessment(
        criteria=[
            CriterionScore(
                requirement="Python", category="must_have", status="met", evidence="Python"
            )
        ],
        summary="Good.",
    )
    github_verif = GitHubVerification(
        username="samlee",
        analyzed_repos=["samlee/demo"],
        verified_skills=["Python"],
    )
    critique = HiringManagerCritique(interview_questions=["Q1?"])
    plan = RewritePlan(rewrites=[])

    mock_llm = _make_mock_llm_for_plan(
        parsed=parsed,
        assessment=assessment,
        github_verif=github_verif,
        critique=critique,
        rewrite_plans=[plan],
    )

    token = override_google_api_key.set("visitor-secret-123")
    try:
        with (
            patch("src.nodes.parse_node.get_llm", side_effect=_capture_key("parse_resume", mock_llm)),
            patch("src.nodes.match_node.get_llm", side_effect=_capture_key("match_jd", mock_llm)),
            patch("src.nodes.github_node.get_llm", side_effect=_capture_key("inspect_github", mock_llm)),
            patch("src.nodes.manager_node.get_llm", side_effect=_capture_key("hiring_manager", mock_llm)),
            patch("src.nodes.github_node.fetch_github_snapshot") as mock_fetch,
        ):
            mock_fetch.return_value.username = "samlee"
            mock_fetch.return_value.error = None
            mock_repo = MagicMock()
            mock_repo.name = "samlee/demo"
            mock_fetch.return_value.repos = [mock_repo]

            graph = build_review_graph()
            list(
                graph.stream(
                    {
                        "raw_resume_text": "Sam Lee\nPython Engineer",
                        "extracted_links": ["https://github.com/samlee"],
                        "job_description": "Python",
                        "rewrite_attempts": 0,
                    },
                    stream_mode="updates",
                )
            )
    finally:
        override_google_api_key.reset(token)

    assert observed_keys["parse_resume"] == "visitor-secret-123"
    assert observed_keys["match_jd"] == "visitor-secret-123"
    assert observed_keys["inspect_github"] == "visitor-secret-123"
    assert observed_keys["hiring_manager"] == "visitor-secret-123"
