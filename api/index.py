"""FastAPI serverless entrypoint for Vercel + local static SPA serving.

Exposes the HireLens AI LangGraph pipeline over HTTP and Server-Sent Events (SSE)
so a static CDN frontend (`public/`) can stream live 7-stage node updates without
modifying `src/graph.py` or any LangGraph node.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    MAX_RESUME_CHARS,
    MAX_REWRITE_RETRIES,
    RUBRIC_WEIGHTS,
    is_host_api_key_configured,
    is_serverless_runtime,
    override_google_api_key,
)
from src.models import ReviewState
from src.tools.pdf_parser import DEFAULT_MAX_PDF_BYTES, parse_resume_pdf
from src.tools.url_fetcher import fetch_job_description, fetch_resume_from_url
from src.ui_helpers import (
    PIPELINE_STAGES,
    SAMPLE_GITHUB_USERNAME,
    SAMPLE_JOB_DESCRIPTION,
    SAMPLE_RESUME_TEXT,
    advance_pipeline_state,
    compute_category_breakdown,
    format_pipeline_error,
    serialize_review_state,
    summarize_node_badge,
)

MAX_HOST_RUNS_PER_SESSION = 5
_QUOTA_COOKIE_NAME = "hirelens_quota"
_QUOTA_TTL_SECONDS = 86_400
_PROCESS_FALLBACK_SECRET = secrets.token_hex(32)


def _quota_signing_secret() -> bytes:
    """Return a consistent HMAC key across Vercel instances when host keys are set."""
    explicit = (os.getenv("QUOTA_SIGNING_SECRET") or "").strip()
    if explicit:
        return hashlib.sha256(explicit.encode()).digest()
    seed = f"{os.getenv('GOOGLE_API_KEY', '')}:{os.getenv('GROQ_API_KEY', '')}".strip(":")
    if seed:
        return hashlib.sha256(f"hirelens:{seed}".encode()).digest()
    return _PROCESS_FALLBACK_SECRET.encode()


def _read_quota_cookie(request: Request) -> int:
    """Verify signed `hirelens_quota` cookie and return valid run count (or 0)."""
    raw = request.cookies.get(_QUOTA_COOKIE_NAME, "")
    if "." not in raw:
        return 0
    payload_b64, sig_hex = raw.rsplit(".", 1)
    expected_sig = hmac.new(
        _quota_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig_hex, expected_sig):
        return 0

    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        runs = int(data.get("runs", 0))
        issued_at = int(data.get("iat", 0))
    except (ValueError, TypeError, json.JSONDecodeError):
        return 0

    now = int(time.time())
    if runs < 0 or issued_at <= 0 or (now - issued_at) > _QUOTA_TTL_SECONDS or issued_at > now + 60:
        return 0
    return runs


def _create_quota_cookie(runs: int) -> str:
    """Sign a quota cookie payload encoding `runs` and issuance timestamp."""
    payload = json.dumps({"runs": max(0, runs), "iat": int(time.time())}, separators=(",", ":"))
    payload_b64 = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii").rstrip("=")
    sig_hex = hmac.new(
        _quota_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256
    ).hexdigest()
    return f"{payload_b64}.{sig_hex}"

app = FastAPI(title="HireLens AI API", version="0.1.0")


class UrlFetchRequest(BaseModel):
    """JSON payload containing a user-provided Drive or Job Posting URL."""

    url: str = Field(default="", description="Public http(s) URL to fetch.")


class ReviewRequest(BaseModel):
    """JSON payload for executing a HireLens AI LangGraph review."""

    resume_text: str = Field(default="", description="Extracted or pasted resume text.")
    job_description: str = Field(default="", description="Target job description text.")
    extracted_links: list[str] = Field(default_factory=list)
    github_username: str | None = None
    visitor_api_key: str | None = None


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    """Format a Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _build_stage_payload(
    *,
    completed: set[str],
    skipped: set[str],
    active: set[str],
    failed: set[str],
    node_notes: dict[str, str],
    node_durations: dict[str, float],
    retry_count: int,
    elapsed: float,
    trimmed: bool = False,
) -> dict[str, Any]:
    done_count = len(completed | skipped)
    pct = min(100, round((done_count / len(PIPELINE_STAGES)) * 100))
    return {
        "completed": sorted(completed),
        "skipped": sorted(skipped),
        "active": sorted(active),
        "failed": sorted(failed),
        "node_notes": dict(node_notes),
        "node_durations": {k: round(v, 2) for k, v in node_durations.items()},
        "retry_count": retry_count,
        "elapsed": round(elapsed, 2),
        "progress_pct": pct,
        "trimmed": trimmed,
    }


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    """Return active LLM stack metadata without exposing any secret values."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    failover_ready = (
        provider == "gemini"
        and is_host_api_key_configured("groq")
        and os.getenv("ENABLE_GROQ_FAILOVER", "true").strip().lower()
        not in ("0", "false", "no", "off")
    )
    models: dict[str, str]
    if provider == "groq":
        models = {"model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")}
    else:
        models = {
            "fast": os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"),
            "reasoning": os.getenv("GEMINI_REASONING_MODEL", "gemini-3.6-flash"),
            "failover_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        }

    return {
        "status": "ok",
        "provider": provider,
        "models": models,
        "failover_ready": failover_ready,
        "host_key_configured": is_host_api_key_configured(provider),
        "github_token_configured": bool((os.getenv("GITHUB_TOKEN") or "").strip()),
        "max_host_runs": MAX_HOST_RUNS_PER_SESSION,
        "host_runs_used": _read_quota_cookie(request),
        "max_pdf_bytes": DEFAULT_MAX_PDF_BYTES,
        "max_resume_chars": MAX_RESUME_CHARS,
        "max_rewrite_retries": MAX_REWRITE_RETRIES,
        "rubric_weights": RUBRIC_WEIGHTS,
    }


@app.get("/api/demo")
def demo_preset() -> dict[str, str]:
    """Return built-in sample resume, JD, and GitHub handle for quick evaluation."""
    return {
        "resume_text": SAMPLE_RESUME_TEXT,
        "job_description": SAMPLE_JOB_DESCRIPTION,
        "github_username": SAMPLE_GITHUB_USERNAME,
    }


@app.post("/api/parse-pdf")
async def parse_pdf_endpoint(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    """Parse an uploaded resume PDF file using PyMuPDF and return extracted text & links."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    if len(raw_bytes) > DEFAULT_MAX_PDF_BYTES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Resume PDF exceeds the {DEFAULT_MAX_PDF_BYTES // (1024 * 1024)} MB upload limit."
            ),
        )
    try:
        result = parse_resume_pdf(raw_bytes)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result.model_dump()


@app.post("/api/fetch-drive")
def fetch_drive_endpoint(payload: UrlFetchRequest) -> dict[str, Any]:
    """Download and parse a resume PDF from a public Google Drive / Docs / PDF URL."""
    result = fetch_resume_from_url(payload.url)
    if result.error or result.extraction is None:
        raise HTTPException(
            status_code=400,
            detail=result.error or "Could not extract a PDF resume from that link.",
        )
    return result.extraction.model_dump()


@app.post("/api/fetch-jd")
def fetch_jd_endpoint(payload: UrlFetchRequest) -> dict[str, Any]:
    """Extract a Job Description from a public job-posting URL."""
    result = fetch_job_description(payload.url)
    if result.error or not result.text:
        raise HTTPException(
            status_code=400,
            detail=result.error or "Could not extract Job Description text from that link.",
        )
    return result.model_dump()


@app.post("/api/review/stream")
def stream_review(payload: ReviewRequest, request: Request) -> StreamingResponse:
    """Stream live 7-stage LangGraph node progress and final results as SSE."""
    raw_resume = payload.resume_text.strip()
    jd_text = payload.job_description.strip()
    if not raw_resume:
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF, fetch a Drive link, or paste resume text first.",
        )
    if not jd_text:
        raise HTTPException(status_code=400, detail="Please paste or fetch a target Job Description.")

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    visitor_key = (payload.visitor_api_key or "").strip() or None
    using_host_key = (
        provider in ("gemini", "groq")
        and not (visitor_key and provider == "gemini")
        and is_host_api_key_configured(provider)
    )
    current_runs = _read_quota_cookie(request)
    if using_host_key and current_runs >= MAX_HOST_RUNS_PER_SESSION:
        hint = (
            "Demo run limit reached (5/5). Paste your own free Gemini API key in the sidebar to continue."
            if provider == "gemini"
            else "Demo run limit reached (5/5) on the host Groq key."
        )
        raise HTTPException(status_code=429, detail=hint)

    was_trimmed = len(raw_resume) > MAX_RESUME_CHARS
    trimmed_resume = raw_resume[:MAX_RESUME_CHARS]
    initial_state: ReviewState = {
        "raw_resume_text": trimmed_resume,
        "extracted_links": list(payload.extracted_links),
        "job_description": jd_text,
        "github_username": (payload.github_username or "").strip() or None,
        "rewrite_attempts": 0,
    }

    def _event_stream() -> Iterator[str]:
        from src.graph import build_review_graph
        from src.nodes.compile_node import compile_report_node

        accumulated: dict[str, Any] = dict(initial_state)
        completed: set[str] = set()
        skipped: set[str] = set()
        active: set[str] = {"parse_resume"}
        failed: set[str] = set()
        node_notes: dict[str, str] = {}
        node_durations: dict[str, float] = {}

        start_time = time.perf_counter()
        last_tick = start_time

        yield _sse_event(
            "stage",
            _build_stage_payload(
                completed=completed,
                skipped=skipped,
                active=active,
                failed=failed,
                node_notes=node_notes,
                node_durations=node_durations,
                retry_count=0,
                elapsed=0.0,
                trimmed=was_trimmed,
            ),
        )

        def _run_with_visitor_key(fn):
            token = override_google_api_key.set(visitor_key)
            try:
                return fn()
            finally:
                override_google_api_key.reset(token)

        try:
            graph = _run_with_visitor_key(build_review_graph)
            stream_iter = iter(graph.stream(initial_state, stream_mode="updates"))
            while True:
                try:
                    event = _run_with_visitor_key(lambda: next(stream_iter))
                except StopIteration:
                    break

                now = time.perf_counter()
                step_dur = now - last_tick
                last_tick = now

                for node_name, update in event.items():
                    update_dict = update if isinstance(update, dict) else {}
                    accumulated.update(update_dict)

                    attempts = int(accumulated.get("rewrite_attempts", 0))
                    stage_key = advance_pipeline_state(
                        completed=completed,
                        skipped=skipped,
                        active=active,
                        node_name=node_name,
                        update=update_dict,
                        attempts=attempts,
                    )
                    node_notes[stage_key] = summarize_node_badge(node_name, update_dict)
                    node_durations[stage_key] = step_dur

                yield _sse_event(
                    "stage",
                    _build_stage_payload(
                        completed=completed,
                        skipped=skipped,
                        active=active,
                        failed=failed,
                        node_notes=node_notes,
                        node_durations=node_durations,
                        retry_count=int(accumulated.get("rewrite_attempts", 0)),
                        elapsed=now - start_time,
                    ),
                )

            elapsed = time.perf_counter() - start_time
            match_report = accumulated.get("match_report")
            breakdown = compute_category_breakdown(match_report) if match_report is not None else []
            serialized = json.loads(serialize_review_state(accumulated))
            yield _sse_event(
                "complete",
                {
                    "result": serialized,
                    "category_breakdown": breakdown,
                    "elapsed": round(elapsed, 2),
                    "provider": os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
                    "used_visitor_key": bool(visitor_key),
                },
            )
        except Exception as exc:  # noqa: BLE001 - stream structured SSE error instead of dropping connection
            elapsed = time.perf_counter() - start_time
            failed = set(active) if active else {"parse_resume"}
            active.clear()
            headline, hint = format_pipeline_error(exc)

            partial_payload: dict[str, Any] | None = None
            partial_breakdown: list[dict[str, Any]] = []
            match_report = accumulated.get("match_report")
            if match_report is not None:
                if not accumulated.get("final_markdown"):
                    accumulated.update(compile_report_node(accumulated))
                partial_breakdown = compute_category_breakdown(match_report)
                partial_payload = json.loads(serialize_review_state(accumulated))

            yield _sse_event(
                "error",
                {
                    "headline": headline,
                    "hint": hint,
                    "detail": str(exc)[:800],
                    "stage": _build_stage_payload(
                        completed=completed,
                        skipped=skipped,
                        active=active,
                        failed=failed,
                        node_notes=node_notes,
                        node_durations=node_durations,
                        retry_count=int(accumulated.get("rewrite_attempts", 0)),
                        elapsed=elapsed,
                    ),
                    "partial_result": partial_payload,
                    "category_breakdown": partial_breakdown,
                    "elapsed": round(elapsed, 2),
                    "provider": os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
                },
            )

    response = StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    if using_host_key:
        response.set_cookie(
            key=_QUOTA_COOKIE_NAME,
            value=_create_quota_cookie(current_runs + 1),
            max_age=_QUOTA_TTL_SECONDS,
            path="/",
            httponly=True,
            samesite="lax",
            secure=is_serverless_runtime(),
        )
    return response


PUBLIC_DIR = PROJECT_ROOT / "public"
if PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="static")
