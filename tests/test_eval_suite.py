"""Offline fixture sanity tests and live LLM calibration evaluation suite.

Run offline unit/UI tests (skips evals by default):
    pytest -v

Run live calibration evaluation against your configured LLM provider:
    pytest -m eval -v -s
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from src.config import is_host_api_key_configured
from src.graph import run_review

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "data" / "fixtures"
REQUIRED_FIXTURES = (
    "backend_ai_jd.txt",
    "strong_match.txt",
    "partial_match.txt",
    "weak_mismatch.txt",
)


def _read_fixture(filename: str) -> str:
    return (FIXTURES_DIR / filename).read_text(encoding="utf-8").strip()


def test_eval_fixtures_exist_and_are_non_empty() -> None:
    """Offline check ensuring all calibration fixture files are present and readable."""
    for name in REQUIRED_FIXTURES:
        path = FIXTURES_DIR / name
        assert path.is_file(), f"Missing fixture file: {path}"
        content = path.read_text(encoding="utf-8").strip()
        assert len(content) > 100, f"Fixture looks unexpectedly empty: {path}"


@pytest.mark.eval
def test_live_calibration_ranking_and_guardrails() -> None:
    """Live eval verifying strong > partial > weak ranking, guardrails, and output completeness."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if not is_host_api_key_configured(provider):
        pytest.skip(
            f"API key for LLM_PROVIDER='{provider}' is not configured in .env; skipping eval."
        )

    jd_text = _read_fixture("backend_ai_jd.txt")
    fixtures = [
        ("strong", "strong_match.txt"),
        ("partial", "partial_match.txt"),
        ("weak", "weak_mismatch.txt"),
    ]

    results: dict[str, dict[str, object]] = {}
    for idx, (tier_name, filename) in enumerate(fixtures):
        if idx > 0:
            # Groq free tier caps at 8,000 TPM; Gemini handles 2.5s RPM pacing.
            time.sleep(15.0 if provider == "groq" else 2.5)
        resume_text = _read_fixture(filename)
        state = run_review(
            resume_text=resume_text,
            job_description=jd_text,
            github_username=None,
        )
        results[tier_name] = state

    print("\n--- Live Calibration Eval Summary ---")
    for tier_name in ("strong", "partial", "weak"):
        st = results[tier_name]
        match = st["match_report"]
        critique = st["critique"]
        rewrites = st["rewrites"] or []
        print(
            f"{tier_name:<8} | Score: {match.weighted_score_pct:5.1f}% "
            f"| Criteria: {len(match.criteria):2d} "
            f"| Guardrail: {st['guardrail_passed']} (attempts={st['rewrite_attempts']}) "
            f"| Qs: {len(critique.interview_questions)} | Rewrites: {len(rewrites)}"
        )

    strong_score = results["strong"]["match_report"].weighted_score_pct
    partial_score = results["partial"]["match_report"].weighted_score_pct
    weak_score = results["weak"]["match_report"].weighted_score_pct

    # 1. Rank-order & separation calibration
    assert strong_score > partial_score > weak_score, (
        f"Expected strong > partial > weak, got "
        f"strong={strong_score}, partial={partial_score}, weak={weak_score}"
    )
    assert strong_score >= 70.0, f"Strong fixture scored too low: {strong_score}"
    assert weak_score <= 40.0, f"Weak mismatch fixture scored too high: {weak_score}"
    assert (strong_score - weak_score) >= 30.0

    # 2. Guardrail & deliverable completeness across all 3 runs
    for tier_name, st in results.items():
        assert st["guardrail_passed"] is True, f"{tier_name} failed anti-hallucination guardrail"
        assert st["rewrite_attempts"] >= 1
        assert 1 <= len(st["critique"].interview_questions) <= 5
        assert len(st["rewrites"] or []) >= 1
        candidate_name = st["parsed_resume"].candidate_name
        assert candidate_name in st["final_markdown"]
        assert f"{st['match_report'].weighted_score_pct:.1f}%" in st["final_markdown"]
