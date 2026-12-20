"""FastAPI serverless endpoint and SSE streaming tests (`api/index.py`)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

from api.index import app
from src.config import override_google_api_key
from src.models import (
    BulletRewrite,
    CriterionScore,
    GitHubVerification,
    HiringManagerCritique,
    MatchEvaluation,
    ParsedResume,
)
from src.tools.pdf_parser import PDFExtractionResult
from src.tools.url_fetcher import JobFetchResult, PDFUrlFetchResult

client = TestClient(app)


def _build_pdf_bytes(text: str, link_uri: str | None = None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    if link_uri:
        page.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(70, 80, 220, 105),
                "uri": link_uri,
            }
        )
    data = doc.tobytes()
    doc.close()
    return data


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in body.strip().split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_raw = ""
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw += line[5:].strip()
        if data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


def test_static_frontend_and_health_and_demo() -> None:
    """Serves static SPA files from public/, plus /api/health and /api/demo."""
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "HireLens AI" in root_resp.text
    assert "styles.css?v=12" in root_resp.text
    assert "app.js?v=12" in root_resp.text
    assert "input-collapse-wrap" in root_resp.text
    assert "github-input-link" in root_resp.text
    assert "toggle-inputs-btn" in root_resp.text
    assert "sidebar-backdrop" in root_resp.text
    assert "resume-char-count" in root_resp.text
    assert "doc-modal-backdrop" in root_resp.text
    assert "doc-modal-doc-slot" in root_resp.text
    assert "doc-modal-mode-slot" in root_resp.text

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert ".hero-box" in css_resp.text
    assert ".sidebar-backdrop.is-open" in css_resp.text
    assert ".toast.is-visible" in css_resp.text
    assert ".doc-modal-backdrop.is-open" in css_resp.text
    assert "prefers-reduced-motion" in css_resp.text
    assert ".fetch-progress" in css_resp.text
    assert ".has-note" in css_resp.text
    assert ".doc-viewer" in css_resp.text
    assert "@media print" in css_resp.text

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert "/api/review/stream" in js_resp.text
    assert "renderSafeMarkdown" in js_resp.text
    assert "renderFetchProgressHtml" in js_resp.text
    assert "buildGithubUrl" in js_resp.text
    assert "copy-bullet-btn" in js_resp.text
    assert "updateResumeCharCounter" in js_resp.text
    assert "data-export-doc" in js_resp.text

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["provider"] in ("gemini", "groq")

    demo_resp = client.get("/api/demo")
    assert demo_resp.status_code == 200
    demo_data = demo_resp.json()
    assert "Alex Rivera" in demo_data["resume_text"]
    assert demo_data["github_username"] == "octocat"


def test_parse_pdf_endpoint_handles_valid_and_invalid_files() -> None:
    """Uploads valid PDF bytes cleanly and rejects invalid payloads with HTTP 400."""
    pdf_bytes = _build_pdf_bytes(
        "Jordan Lee\nPython Engineer",
        link_uri="https://github.com/jordanlee",
    )
    ok_resp = client.post(
        "/api/parse-pdf",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert "Jordan Lee" in data["raw_text"]
    assert data["detected_github_username"] == "jordanlee"

    bad_resp = client.post(
        "/api/parse-pdf",
        files={"file": ("bad.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert bad_resp.status_code == 400
    assert "corrupted or encrypted" in bad_resp.json()["detail"]


def test_fetch_drive_and_jd_endpoints() -> None:
    """Drive and JD fetch endpoints wrap url_fetcher results cleanly."""
    fake_pdf = PDFUrlFetchResult(
        source_url="https://drive.google.com/file/d/abc/view",
        resolved_url="https://drive.google.com/uc?export=download&id=abc",
        extraction=PDFExtractionResult(
            raw_text="Jordan Lee\nLangGraph Developer",
            extracted_links=["https://github.com/jordanlee"],
            detected_github_username="jordanlee",
            page_count=1,
        ),
    )
    with patch("api.index.fetch_resume_from_url", return_value=fake_pdf):
        resp = client.post("/api/fetch-drive", json={"url": "https://drive.google.com/file/d/abc/view"})
    assert resp.status_code == 200
    assert resp.json()["detected_github_username"] == "jordanlee"

    fake_jd = JobFetchResult(
        source_url="https://boards.greenhouse.io/acme/jobs/1",
        resolved_url="https://boards.greenhouse.io/acme/jobs/1",
        title="AI Engineer",
        company="Acme",
        text="AI Engineer — Acme\n\nBuild Python agents.",
        extraction_method="jsonld",
    )
    with patch("api.index.fetch_job_description", return_value=fake_jd):
        jd_resp = client.post("/api/fetch-jd", json={"url": "https://boards.greenhouse.io/acme/jobs/1"})
    assert jd_resp.status_code == 200
    assert jd_resp.json()["extraction_method"] == "jsonld"


def test_review_stream_sse_emits_stages_complete_and_contextvar() -> None:
    """POST /api/review/stream streams stage SSE frames, complete result, and isolates visitor key."""
    observed_key: str | None = None

    def _mock_stream(*_args, **_kwargs):
        nonlocal observed_key
        observed_key = override_google_api_key.get()
        yield {
            "parse_resume": {
                "parsed_resume": ParsedResume(candidate_name="Alex Rivera", skills=["Python"]),
                "github_username": "octocat",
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
                            evidence="Python",
                        )
                    ],
                    weighted_score_pct=100.0,
                    summary="Great Python fit.",
                )
            }
        }
        yield {
            "inspect_github": {
                "github_report": GitHubVerification(
                    username="octocat",
                    analyzed_repos=["octocat/Hello-World"],
                    verified_skills=["Python"],
                )
            }
        }
        yield {
            "hiring_manager": {
                "critique": HiringManagerCritique(
                    vague_bullets=["Built APIs"],
                    interview_questions=["How did you measure p95 latency?"],
                )
            }
        }
        yield {
            "rewrite_coach": {
                "rewrites": [
                    BulletRewrite(
                        original_bullet="Built APIs",
                        rewritten_xyz="Cut p95 latency by [X%] via FastAPI.",
                        missing_info_prompt="What was your latency drop?",
                    )
                ],
                "rewrite_attempts": 1,
            }
        }
        yield {"guardrail_check": {"guardrail_passed": True, "guardrail_feedback": None}}
        yield {"compile_report": {"final_markdown": "# HireLens AI Report: Alex Rivera"}}

    fake_graph = MagicMock()
    fake_graph.stream.side_effect = _mock_stream

    with patch("src.graph.build_review_graph", return_value=fake_graph):
        resp = client.post(
            "/api/review/stream",
            json={
                "resume_text": "Alex Rivera Python Engineer",
                "job_description": "Need Python engineer",
                "visitor_api_key": "AIza_visitor_123",
            },
        )

    assert resp.status_code == 200
    assert observed_key == "AIza_visitor_123"
    assert override_google_api_key.get() is None

    events = _parse_sse_events(resp.text)
    names = [name for name, _ in events]
    assert "stage" in names
    assert names[-1] == "complete"
    complete_payload = events[-1][1]
    assert complete_payload["result"]["match_report"]["weighted_score_pct"] == 100.0
    assert complete_payload["used_visitor_key"] is True


def test_review_stream_sse_emits_error_and_partial_results_on_failure() -> None:
    """When downstream node fails after match_jd, SSE error includes failed stage & partial result."""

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
                            evidence="Python",
                        )
                    ],
                    weighted_score_pct=90.0,
                    summary="Strong match.",
                )
            }
        }
        yield {"skip_github": {"github_report": None}}
        raise RuntimeError("429 RateLimitError: TPM limit reached")

    fake_graph = MagicMock()
    fake_graph.stream.side_effect = _failing_stream

    with patch("src.graph.build_review_graph", return_value=fake_graph):
        resp = client.post(
            "/api/review/stream",
            json={"resume_text": "Alex Rivera", "job_description": "Python"},
        )

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert events[-1][0] == "error"
    err = events[-1][1]
    assert "429" in err["headline"]
    assert err["stage"]["failed"] == ["hiring_manager"]
    assert err["partial_result"]["match_report"]["weighted_score_pct"] == 90.0
    assert "HireLens AI Report: Alex Rivera" in err["partial_result"]["final_markdown"]


def test_server_side_signed_quota_cookie_blocks_sixth_host_run(monkeypatch) -> None:
    """Server-side HMAC quota cookie tracks host runs, rejects tampered cookies, and enforces 429."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza_host_key_123")
    monkeypatch.setenv("QUOTA_SIGNING_SECRET", "unit-test-secret")

    fake_graph = MagicMock()
    fake_graph.stream.side_effect = lambda *_a, **_kw: iter(
        [{"compile_report": {"final_markdown": "# Done"}}]
    )

    local_client = TestClient(app)
    with patch("src.graph.build_review_graph", return_value=fake_graph):
        for expected_run in range(1, 6):
            r = local_client.post(
                "/api/review/stream",
                json={"resume_text": "Alex", "job_description": "Python"},
            )
            assert r.status_code == 200
            assert local_client.get("/api/health").json()["host_runs_used"] == expected_run

        # 6th host run is blocked server-side with HTTP 429
        blocked = local_client.post(
            "/api/review/stream",
            json={"resume_text": "Alex", "job_description": "Python"},
        )
        assert blocked.status_code == 429
        assert "5/5" in blocked.json()["detail"]

        # Visitor Gemini key bypasses host cap even when cookie is at 5/5
        visitor_ok = local_client.post(
            "/api/review/stream",
            json={
                "resume_text": "Alex",
                "job_description": "Python",
                "visitor_api_key": "AIza_visitor_override",
            },
        )
        assert visitor_ok.status_code == 200

    # Tampered cookie is ignored safely (treated as 0)
    local_client.cookies.clear()
    local_client.cookies.set("hirelens_quota", "eyJydW5zIjowfQ.bad_signature")
    assert local_client.get("/api/health").json()["host_runs_used"] == 0
