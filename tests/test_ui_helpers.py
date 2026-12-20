"""Unit tests for UI helpers, animated HTML/SVG renderers, and Streamlit AppTest."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from src.models import (
    BulletRewrite,
    CriterionScore,
    GitHubVerification,
    HiringManagerCritique,
    MatchEvaluation,
    ParsedResume,
)
from src.ui_helpers import (
    SAMPLE_GITHUB_USERNAME,
    advance_pipeline_state,
    apply_placeholders,
    compute_category_breakdown,
    extract_placeholders,
    format_node_status,
    format_pipeline_error,
    render_category_bars_html,
    render_pipeline_stepper_html,
    render_score_ring_svg,
    render_skeleton_cards_html,
    serialize_review_state,
)


def test_compute_category_breakdown_aggregates_active_categories() -> None:
    """Category breakdown computes percentages only for categories present in criteria."""
    report = MatchEvaluation(
        criteria=[
            CriterionScore(
                requirement="Python", category="must_have", status="met", evidence="Python"
            ),
            CriterionScore(
                requirement="K8s", category="must_have", status="missing", evidence="None"
            ),
            CriterionScore(
                requirement="Seniority", category="seniority", status="partial", evidence="3 yrs"
            ),
        ],
        weighted_score_pct=50.0,
        summary="Summary",
    )
    breakdown = compute_category_breakdown(report)
    assert [b["key"] for b in breakdown] == ["must_have", "seniority"]
    assert breakdown[0]["score_pct"] == 50.0
    assert breakdown[1]["score_pct"] == 50.0


def test_extract_and_apply_placeholders() -> None:
    """Dynamic placeholder extractor preserves order and applies partial/full replacements."""
    text = "Accomplished [X%] faster queries as measured by [T ms] latency, saving [X%]."
    assert extract_placeholders(text) == ["[X%]", "[T ms]"]
    updated = apply_placeholders(text, {"[X%]": "35%", "[T ms]": ""})
    assert updated == "Accomplished 35% faster queries as measured by [T ms] latency, saving 35%."


def test_format_node_status_and_serialize_review_state() -> None:
    """Stream status messages and JSON serialization work cleanly with Pydantic models."""
    parsed = ParsedResume(candidate_name="Alex Rivera", skills=["Python", "FastAPI"])
    msg = format_node_status("parse_resume", {"parsed_resume": parsed, "github_username": "octocat"})
    assert "2 skills" in msg
    assert "octocat" in msg

    serialized = serialize_review_state({"parsed_resume": parsed, "final_markdown": "# Report"})
    loaded = json.loads(serialized)
    assert loaded["parsed_resume"]["candidate_name"] == "Alex Rivera"
    assert loaded["final_markdown"] == "# Report"


def test_advance_pipeline_state_parallel_and_retry_flow() -> None:
    """Tracks parallel match_jd + github_branch join and guardrail retry loop."""
    completed: set[str] = set()
    skipped: set[str] = set()
    active: set[str] = {"parse_resume"}

    advance_pipeline_state(completed, skipped, active, "parse_resume", {})
    assert active == {"match_jd", "github_branch"}

    # Finishing match_jd alone must not start hiring_manager until github_branch also finishes
    advance_pipeline_state(completed, skipped, active, "match_jd", {})
    assert active == {"github_branch"}

    advance_pipeline_state(completed, skipped, active, "skip_github", {})
    assert "github_branch" in skipped
    assert active == {"hiring_manager"}

    advance_pipeline_state(completed, skipped, active, "hiring_manager", {})
    advance_pipeline_state(completed, skipped, active, "rewrite_coach", {}, attempts=1)
    assert active == {"guardrail_check"}

    # Guardrail failure at attempt 1 (< MAX_REWRITE_RETRIES=2) loops back to rewrite_coach
    advance_pipeline_state(
        completed, skipped, active, "guardrail_check", {"guardrail_passed": False}, attempts=1
    )
    assert active == {"rewrite_coach"}
    assert "rewrite_coach" not in completed


def test_html_and_svg_renderers_escape_and_style() -> None:
    """HTML/SVG builders produce expected states, colors, and XSS-escaped output."""
    stepper_html = render_pipeline_stepper_html(
        completed={"parse_resume", "match_jd"},
        skipped={"github_branch"},
        active={"hiring_manager"},
        node_notes={"match_jd": "<script>alert(1)</script>"},
        node_durations={"match_jd": 1.4},
        retry_count=2,
        elapsed=3.2,
    )
    assert "<script>alert(1)</script>" not in stepper_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in stepper_html
    assert "is-active" in stepper_html
    assert "is-done" in stepper_html
    assert "is-skipped" in stepper_html
    assert "Retry" in stepper_html

    ring_high = render_score_ring_svg(82.5)
    assert "#059669" in ring_high
    assert "82.5%" in ring_high
    assert "Strong Fit" in ring_high

    ring_low = render_score_ring_svg(35.0)
    assert "#DC2626" in ring_low
    assert "Major Gaps" in ring_low

    assert "skel-grid" in render_skeleton_cards_html()
    bars = render_category_bars_html(
        [{"label": "Must-Have", "weight_pct": 50, "score_pct": 80.0}]
    )
    assert "Must-Have" in bars
    assert "80%" in bars


def test_streamlit_app_renders_loads_preset_and_runs_mocked_stream() -> None:
    """AppTest verifies app.py boots, loads demo preset, and renders animated 5-tab UI."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    demo_btn = next(b for b in at.sidebar.button if "Load Sample" in b.label)
    demo_btn.click().run()
    assert not at.exception
    assert at.session_state["github_input"] == SAMPLE_GITHUB_USERNAME
    assert "Alex Rivera" in at.session_state["resume_text_input"]

    fake_events = [
        {
            "parse_resume": {
                "parsed_resume": ParsedResume(candidate_name="Alex Rivera", skills=["Python"]),
                "github_username": "octocat",
            }
        },
        {
            "match_jd": {
                "match_report": MatchEvaluation(
                    criteria=[
                        CriterionScore(
                            requirement="Python",
                            category="must_have",
                            status="met",
                            evidence="4 yrs Python",
                        )
                    ],
                    weighted_score_pct=100.0,
                    summary="Strong Python match.",
                )
            }
        },
        {
            "inspect_github": {
                "github_report": GitHubVerification(
                    username="octocat",
                    analyzed_repos=["octocat/Hello-World"],
                    verified_skills=["Python"],
                    undersold_projects=[],
                    inconsistencies=[],
                )
            }
        },
        {
            "hiring_manager": {
                "critique": HiringManagerCritique(
                    vague_bullets=["Worked on caching"],
                    missing_metrics=["No latency numbers"],
                    red_flags=[],
                    interview_questions=["How did you measure cache hit rate?"],
                )
            }
        },
        {
            "rewrite_coach": {
                "rewrites": [
                    BulletRewrite(
                        original_bullet="Worked on caching",
                        rewritten_xyz="Cut p95 latency by [X%] via Redis caching.",
                        missing_info_prompt="What was your latency improvement?",
                    )
                ],
                "rewrite_attempts": 1,
            }
        },
        {"guardrail_check": {"guardrail_passed": True, "guardrail_feedback": None}},
        {"compile_report": {"final_markdown": "# HireLens AI Report: Alex Rivera"}},
    ]

    fake_graph = MagicMock()
    fake_graph.stream.return_value = iter(fake_events)

    with patch("src.graph.build_review_graph", return_value=fake_graph):
        run_btn = next(b for b in at.button if "Run HireLens" in b.label)
        run_btn.click().run()

    assert not at.exception
    assert at.session_state["review_result"]["match_report"].weighted_score_pct == 100.0
    assert len(at.tabs) == 5

    export_radio = next(r for r in at.radio if r.label == "Preview Deliverable")
    export_radio.set_value("📝 My Bullets & Prep").run()
    assert not at.exception
    export_radio.set_value("🧾 Structured JSON").run()
    assert not at.exception


def test_build_customized_notes_markdown() -> None:
    """Export helper formats user-edited XYZ bullets and practice interview answers."""
    from src.ui_helpers import build_customized_notes_markdown

    md = build_customized_notes_markdown(
        customized_bullets=[
            {"original": "Built APIs", "customized": "Cut latency 30% via FastAPI.", "ready": True}
        ],
        questions=["How did you tune indexes?"],
        practice_notes={1: "Used composite B-tree indexes."},
    )
    assert "# HireLens AI — Customized Bullets & Interview Prep" in md
    assert "Bullet 1 (Ready)" in md
    assert "Cut latency 30% via FastAPI." in md
    assert "Used composite B-tree indexes." in md


def test_streamlit_app_drive_link_and_job_link_fetch() -> None:
    """AppTest verifies Drive Link resume fetch and Fetch JD pre-fill without exceptions."""
    from src.tools.pdf_parser import PDFExtractionResult
    from src.tools.url_fetcher import JobFetchResult, PDFUrlFetchResult

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    # Switch Card 1 input mode to Drive Link and fetch mocked Drive resume
    at.session_state["input_mode"] = "Drive Link"
    at.run()
    assert not at.exception

    drive_input = next(t for t in at.text_input if "Drive" in t.label)
    drive_input.set_value("https://drive.google.com/file/d/abc123/view")
    jd_url_input = next(t for t in at.text_input if "Job Posting URL" in t.label)
    jd_url_input.set_value("https://boards.greenhouse.io/acme/jobs/1")

    fake_pdf_res = PDFUrlFetchResult(
        source_url="https://drive.google.com/file/d/abc123/view",
        resolved_url="https://drive.google.com/uc?export=download&id=abc123",
        extraction=PDFExtractionResult(
            raw_text="Jordan Lee\nBuilt LangGraph evaluation workflows.",
            extracted_links=["https://github.com/jordanlee"],
            detected_github_username="jordanlee",
            page_count=1,
        ),
    )
    fake_jd_res = JobFetchResult(
        source_url="https://boards.greenhouse.io/acme/jobs/1",
        resolved_url="https://boards.greenhouse.io/acme/jobs/1",
        title="AI Engineer",
        company="Acme",
        text="AI Engineer — Acme\n\nBuild Python + LangGraph agents with deterministic evals.",
        extraction_method="jsonld",
    )

    with (
        patch("src.tools.url_fetcher.fetch_resume_from_url", return_value=fake_pdf_res),
        patch("src.tools.url_fetcher.fetch_job_description", return_value=fake_jd_res),
    ):
        fetch_drive_btn = next(b for b in at.button if b.label == "Fetch PDF")
        fetch_drive_btn.click().run()
        assert not at.exception
        assert at.session_state["drive_fetch_error"] is None
        assert at.session_state["github_input"] == "jordanlee"
        assert at.session_state["drive_extraction"] is not None

        fetch_jd_btn = next(b for b in at.button if b.label == "Fetch JD")
        fetch_jd_btn.click().run()
        assert not at.exception
        assert at.session_state["jd_fetch_error"] is None
        assert "AI Engineer — Acme" in at.session_state["jd_input"]


def test_format_pipeline_error_and_failed_stepper() -> None:
    """Error classifier maps auth/429/503 errors cleanly and stepper marks failed nodes red."""
    auth_head, auth_hint = format_pipeline_error(RuntimeError("400 INVALID_ARGUMENT: API_KEY_INVALID"))
    assert "authentication failed" in auth_head.lower()
    assert "Secrets" in auth_hint

    rate_head, _ = format_pipeline_error(RuntimeError("429 rate limit exceeded on TPM"))
    assert "429" in rate_head

    down_head, _ = format_pipeline_error(RuntimeError("503 UNAVAILABLE"))
    assert "unavailable" in down_head.lower()

    html_out = render_pipeline_stepper_html(
        completed={"parse_resume", "match_jd"},
        skipped={"github_branch"},
        active=set(),
        failed={"hiring_manager"},
        elapsed=4.2,
    )
    assert "is-failed" in html_out
    assert "Pipeline stopped on error" in html_out


def test_streamlit_app_renders_friendly_error_and_partial_results() -> None:
    """When graph.stream fails downstream after match_jd, partial results still render cleanly."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    demo_btn = next(b for b in at.sidebar.button if "Load Sample" in b.label)
    demo_btn.click().run()

    def _failing_stream(*_args, **_kwargs):
        yield {
            "parse_resume": {
                "parsed_resume": ParsedResume(candidate_name="Alex Rivera", skills=["Python"]),
                "github_username": None,
            }
        }
        yield {
            "match_jd": {
                "match_report": MatchEvaluation(
                    criteria=[
                        CriterionScore(
                            requirement="Python",
                            category="must_have",
                            status="met",
                            evidence="4 yrs Python",
                        )
                    ],
                    weighted_score_pct=88.0,
                    summary="Strong Python match.",
                )
            }
        }
        yield {"skip_github": {"github_report": None}}
        raise RuntimeError("429 RateLimitError: TPM limit reached")

    fake_graph = MagicMock()
    fake_graph.stream.side_effect = _failing_stream

    with patch("src.graph.build_review_graph", return_value=fake_graph):
        run_btn = next(b for b in at.button if "Run HireLens" in b.label)
        run_btn.click().run()

    assert not at.exception
    assert any("Free-tier rate limit reached" in e.value for e in at.error)
    assert any("partial results" in w.value.lower() for w in at.warning)
    assert at.session_state["review_result"]["match_report"].weighted_score_pct == 88.0

