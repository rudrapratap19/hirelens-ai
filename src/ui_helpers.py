"""Pure-Python UI helpers, demo presets, animated HTML/SVG builders, and serialization."""

from __future__ import annotations

import html
import json
import math
import re
from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from src.config import MAX_REWRITE_RETRIES, RUBRIC_WEIGHTS, is_auth_or_client_error
from src.models import MatchEvaluation, ReviewState

CATEGORY_LABELS: dict[str, str] = {
    "must_have": "Must-Have Skills",
    "seniority": "Seniority & Ownership",
    "nice_to_have": "Nice-to-Have",
    "domain": "Domain Alignment",
}

PIPELINE_STAGES: list[tuple[str, str]] = [
    ("parse_resume", "Parse"),
    ("match_jd", "JD Match"),
    ("github_branch", "GitHub"),
    ("hiring_manager", "Manager"),
    ("rewrite_coach", "Rewriter"),
    ("guardrail_check", "Guardrail"),
    ("compile_report", "Compile"),
]

SAMPLE_RESUME_TEXT = """Alex Rivera
Senior Backend & AI Platform Engineer | San Francisco, CA
Email: alex.rivera@example.com | GitHub: https://github.com/octocat

SUMMARY
Backend engineer with 4 years of experience building Python APIs, async data pipelines,
and containerized services.

EXPERIENCE
CloudScale Systems — Backend Engineer (2023 - Present)
- Built FastAPI microservices and PostgreSQL data models for customer analytics.
- Deployed containerized workloads using Docker and GitHub Actions CI/CD.
- Worked on caching and query tuning for internal reporting dashboards.

DataPulse Labs — Junior Software Engineer (2021 - 2023)
- Maintained ETL scripts in Python and automated weekly CSV ingestion jobs.
- Assisted senior engineers with unit testing and API documentation.

PROJECTS
- TaskQueue Engine: Built a lightweight async task runner in Python and Redis.

EDUCATION
B.S. in Computer Science, State University (2021)

SKILLS
Python, FastAPI, PostgreSQL, Docker, Redis, Git, Pytest, REST APIs
"""

SAMPLE_JOB_DESCRIPTION = """Senior Python Backend Engineer (AI Platform)

Requirements:
- Must have 4+ years of production Python backend experience (FastAPI or Django).
- Strong PostgreSQL query optimization and schema design experience.
- Experience deploying containerized workloads with Docker and Kubernetes.
- Experience designing LLM / agentic workflows (LangGraph or LangChain) is a strong plus.
- Proven track record of measurable latency or reliability improvements in production systems.
"""

SAMPLE_GITHUB_USERNAME = "octocat"

_PLACEHOLDER_PATTERN = re.compile(r"\[[^\]]+\]")
_STATUS_POINTS: dict[str, float] = {"met": 1.0, "partial": 0.5, "missing": 0.0}


def compute_category_breakdown(match_report: MatchEvaluation) -> list[dict[str, Any]]:
    """Aggregate criterion scores per active rubric category for progress bars."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for criterion in match_report.criteria:
        grouped[criterion.category].append(_STATUS_POINTS[criterion.status])

    breakdown: list[dict[str, Any]] = []
    for key, label in CATEGORY_LABELS.items():
        scores = grouped.get(key)
        if not scores:
            continue
        pct = round((sum(scores) / len(scores)) * 100.0, 1)
        breakdown.append(
            {
                "key": key,
                "label": label,
                "weight_pct": int(RUBRIC_WEIGHTS.get(key, 0.0) * 100),
                "score_pct": pct,
                "count": len(scores),
            }
        )
    return breakdown


def extract_placeholders(text: str) -> list[str]:
    """Return unique `[bracketed]` placeholders in first-seen order."""
    seen: set[str] = set()
    placeholders: list[str] = []
    for match in _PLACEHOLDER_PATTERN.findall(text):
        if match not in seen:
            seen.add(match)
            placeholders.append(match)
    return placeholders


def apply_placeholders(text: str, replacements: dict[str, str]) -> str:
    """Replace filled placeholders in `text` while keeping unfilled ones intact."""
    result = text
    for placeholder, value in replacements.items():
        cleaned = value.strip()
        if cleaned:
            result = result.replace(placeholder, cleaned)
    return result


def format_node_status(node_name: str, update: dict[str, Any]) -> str:
    """Format a LangGraph `stream_mode='updates'` event into a readable status line."""
    if node_name == "parse_resume":
        parsed = update.get("parsed_resume")
        skills_n = len(parsed.skills) if parsed else 0
        roles_n = len(parsed.experience) if parsed else 0
        gh = update.get("github_username") or "none"
        return f"**Parsed Resume:** {skills_n} skills, {roles_n} experience entries (GitHub: `{gh}`)"

    if node_name == "match_jd":
        match = update.get("match_report")
        score = f"{match.weighted_score_pct:.1f}%" if match else "N/A"
        criteria_n = len(match.criteria) if match else 0
        return f"**JD Matcher:** Graded {criteria_n} requirements — Score **{score}**"

    if node_name == "inspect_github":
        gh = update.get("github_report")
        repos_n = len(gh.analyzed_repos) if gh else 0
        return f"**GitHub Verifier:** Inspected {repos_n} public repositories"

    if node_name == "skip_github":
        return "**GitHub Verifier:** Skipped (no GitHub username provided/detected)"

    if node_name == "hiring_manager":
        critique = update.get("critique")
        q_n = len(critique.interview_questions) if critique else 0
        return f"**Skeptical Hiring Manager:** Flagged gaps & crafted {q_n} interview questions"

    if node_name == "rewrite_coach":
        rewrites = update.get("rewrites") or []
        attempt = update.get("rewrite_attempts", 1)
        return f"**Rewrite Coach:** Drafted {len(rewrites)} XYZ rewrites (Attempt #{attempt})"

    if node_name == "guardrail_check":
        if update.get("guardrail_passed", True):
            return "**Truthfulness Guardrail:** Passed — zero fabricated numbers"
        return "**Truthfulness Guardrail:** Caught ungrounded numbers — triggering retry"

    if node_name == "compile_report":
        return "**Report Compiler:** Assembled final Markdown & JSON deliverables"

    return f"**{node_name}:** Completed"


def summarize_node_badge(node_name: str, update: dict[str, Any]) -> str:
    """Return a compact 1-3 word badge summary for a stepper card."""
    if node_name == "parse_resume":
        parsed = update.get("parsed_resume")
        return f"{len(parsed.skills)} skills" if parsed else "Parsed"
    if node_name == "match_jd":
        match = update.get("match_report")
        return f"{match.weighted_score_pct:.0f}% fit" if match else "Scored"
    if node_name == "inspect_github":
        gh = update.get("github_report")
        return f"{len(gh.analyzed_repos)} repos" if gh else "Checked"
    if node_name == "skip_github":
        return "Skipped"
    if node_name == "hiring_manager":
        critique = update.get("critique")
        return f"{len(critique.interview_questions)} Qs" if critique else "Reviewed"
    if node_name == "rewrite_coach":
        rewrites = update.get("rewrites") or []
        attempt = update.get("rewrite_attempts", 1)
        suffix = f" (R{attempt})" if attempt > 1 else ""
        return f"{len(rewrites)} bullets{suffix}"
    if node_name == "guardrail_check":
        return "Verified" if update.get("guardrail_passed", True) else "Retrying"
    if node_name == "compile_report":
        return "Ready"
    return "Done"


def advance_pipeline_state(
    completed: set[str],
    skipped: set[str],
    active: set[str],
    node_name: str,
    update: dict[str, Any],
    attempts: int = 0,
) -> str:
    """Update stage sets accurately across parallel fan-out and guardrail retries.

    Returns the canonical stage key updated (`github_branch` for inspect/skip).
    """
    stage_key = "github_branch" if node_name in ("inspect_github", "skip_github") else node_name
    active.discard(stage_key)

    if node_name == "skip_github":
        skipped.add(stage_key)
    else:
        completed.add(stage_key)

    if stage_key == "parse_resume":
        active.update({"match_jd", "github_branch"})
    elif stage_key in ("match_jd", "github_branch"):
        if "match_jd" in completed and ("github_branch" in completed or "github_branch" in skipped):
            active.add("hiring_manager")
    elif stage_key == "hiring_manager":
        active.add("rewrite_coach")
    elif stage_key == "rewrite_coach":
        active.add("guardrail_check")
    elif stage_key == "guardrail_check":
        passed = bool(update.get("guardrail_passed", True))
        if not passed and attempts < MAX_REWRITE_RETRIES:
            completed.discard("rewrite_coach")
            completed.discard("guardrail_check")
            active.add("rewrite_coach")
        else:
            active.add("compile_report")
    elif stage_key == "compile_report":
        active.clear()

    return stage_key


def render_pipeline_stepper_html(
    completed: set[str],
    skipped: set[str],
    active: set[str],
    node_notes: dict[str, str] | None = None,
    node_durations: dict[str, float] | None = None,
    retry_count: int = 0,
    elapsed: float = 0.0,
    failed: set[str] | None = None,
) -> str:
    """Render an animated 7-stage LangGraph pipeline stepper for `st.html()`."""
    notes = node_notes or {}
    durations = node_durations or {}
    failed_set = failed or set()
    total_stages = len(PIPELINE_STAGES)
    done_count = len(completed | skipped)
    pct = min(100, round((done_count / total_stages) * 100))

    cards: list[str] = []
    for idx, (key, title) in enumerate(PIPELINE_STAGES, start=1):
        is_failed = key in failed_set
        is_active = key in active and not is_failed
        is_done = key in completed and not is_failed
        is_skipped = key in skipped and not is_failed

        if is_failed:
            state_cls = "is-failed"
            icon_html = '<span class="step-fail">✗</span>'
            sub_text = "Failed"
        elif is_active:
            state_cls = "is-active"
            icon_html = '<span class="step-dot pulse-dot"></span>'
            sub_text = "Retry #2..." if (key == "rewrite_coach" and retry_count >= 1) else "Running..."
        elif is_done:
            state_cls = "is-done"
            icon_html = '<span class="step-check">✓</span>'
            note = notes.get(key, "Done")
            dur = durations.get(key)
            sub_text = f"{note} · {dur:.1f}s" if dur is not None else note
        elif is_skipped:
            state_cls = "is-skipped"
            icon_html = '<span class="step-skip">—</span>'
            sub_text = "Skipped"
        else:
            state_cls = "is-pending"
            icon_html = f'<span class="step-num">{idx}</span>'
            sub_text = "Queued"

        retry_badge = (
            '<span class="retry-pill">Retry</span>'
            if key == "rewrite_coach" and retry_count > 1
            else ""
        )

        cards.append(
            f'<div class="step-card {state_cls}">'
            f'<div class="step-head">{icon_html}<span class="step-title">{html.escape(title)}</span>{retry_badge}</div>'
            f'<div class="step-sub">{html.escape(sub_text)}</div>'
            "</div>"
        )

    if failed_set:
        status_label = "Pipeline stopped on error"
    elif done_count == total_stages and not active:
        status_label = "Pipeline complete"
    else:
        status_label = "Executing LangGraph nodes"
    return (
        "<style>"
        "@keyframes pulseGlow{0%,100%{box-shadow:0 0 0 0 rgba(79,70,229,.45);transform:scale(1)}"
        "50%{box-shadow:0 0 0 7px rgba(79,70,229,0);transform:scale(1.12)}}"
        "@keyframes shimmerSweep{0%{background-position:-200% 0}100%{background-position:200% 0}}"
        ".stepper-wrap{background:#FFFFFF;border:1px solid #E2E8F0;box-shadow:0 4px 16px rgba(15,23,42,.05);"
        "border-radius:14px;padding:16px 18px;font-family:system-ui,-apple-system,sans-serif;color:#0F172A;}"
        ".stepper-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;font-size:13px;}"
        ".stepper-status{font-weight:600;color:#0F172A;display:flex;align-items:center;gap:8px;}"
        ".stepper-meta{font-variant-numeric:tabular-nums;color:#64748B;font-size:12px;font-weight:500;}"
        ".bar-track{height:6px;background:#E2E8F0;border-radius:999px;overflow:hidden;margin-bottom:14px;}"
        ".bar-fill{height:100%;border-radius:999px;transition:width .45s cubic-bezier(.4,0,.2,1);"
        "background:linear-gradient(90deg,#4F46E5,#0EA5E9,#4F46E5);background-size:200% 100%;"
        "animation:shimmerSweep 2.2s linear infinite;}"
        ".steps-grid{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:8px;}"
        "@media(max-width:900px){.steps-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}"
        ".step-card{padding:9px 10px;border-radius:10px;border:1px solid #E2E8F0;"
        "background:#F8FAFC;transition:all .25s ease;}"
        ".step-card.is-active{border-color:#6366F1;background:#EEF2FF;}"
        ".step-card.is-done{border-color:#A7F3D0;background:#ECFDF5;}"
        ".step-card.is-failed{border-color:#FECACA;background:#FEF2F2;}"
        ".step-card.is-skipped,.step-card.is-pending{opacity:.65;}"
        ".step-head{display:flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:#0F172A;margin-bottom:3px;}"
        ".step-title{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".step-sub{font-size:11px;color:#475569;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}"
        ".step-dot{width:9px;height:9px;border-radius:50%;background:#4F46E5;display:inline-block;flex-shrink:0;}"
        ".pulse-dot{animation:pulseGlow 1.3s ease-in-out infinite;}"
        ".step-check{color:#059669;font-weight:700;font-size:12px;}"
        ".step-fail{color:#DC2626;font-weight:700;font-size:12px;}"
        ".step-skip,.step-num{color:#64748B;font-size:11px;font-weight:600;}"
        ".retry-pill{margin-left:auto;font-size:10px;padding:1px 6px;border-radius:999px;"
        "background:#FEF3C7;color:#B45309;border:1px solid #FCD34D;}"
        "</style>"
        '<div class="stepper-wrap">'
        '<div class="stepper-top">'
        f'<div class="stepper-status">{html.escape(status_label)}</div>'
        f'<div class="stepper-meta">{pct}% · {elapsed:.1f}s</div>'
        "</div>"
        f'<div class="bar-track"><div class="bar-fill" style="width:{pct}%;"></div></div>'
        f'<div class="steps-grid">{"".join(cards)}</div>'
        "</div>"
    )


def render_skeleton_cards_html() -> str:
    """Render 4 light shimmer skeleton cards while the AI pipeline executes."""
    skeleton = (
        '<div class="skel-card">'
        '<div class="skel-line skel-short"></div>'
        '<div class="skel-line skel-big"></div>'
        '<div class="skel-line skel-med"></div>'
        "</div>"
    )
    return (
        "<style>"
        "@keyframes skelShimmer{0%{background-position:-200% 0}100%{background-position:200% 0}}"
        ".skel-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:10px;}"
        "@media(max-width:900px){.skel-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}"
        ".skel-card{padding:14px;border-radius:12px;border:1px solid #E2E8F0;background:#FFFFFF;"
        "box-shadow:0 2px 8px rgba(15,23,42,.04);}"
        ".skel-line{border-radius:6px;background:linear-gradient(90deg,#E2E8F0 25%,#F1F5F9 50%,#E2E8F0 75%);"
        "background-size:200% 100%;animation:skelShimmer 1.5s infinite linear;}"
        ".skel-short{height:10px;width:45%;margin-bottom:10px;}"
        ".skel-big{height:24px;width:62%;margin-bottom:8px;}"
        ".skel-med{height:10px;width:78%;}"
        "</style>"
        f'<div class="skel-grid">{skeleton * 4}</div>'
    )


def render_score_ring_svg(score_pct: float) -> str:
    """Return an animated circular SVG gauge colored by fit tier for light theme."""
    clamped = max(0.0, min(100.0, float(score_pct)))
    radius = 36.0
    circumference = 2.0 * math.pi * radius
    target_offset = circumference * (1.0 - clamped / 100.0)

    if clamped >= 75.0:
        ring_color, tier_label = "#059669", "Strong Fit"
    elif clamped >= 50.0:
        ring_color, tier_label = "#D97706", "Moderate Fit"
    else:
        ring_color, tier_label = "#DC2626", "Major Gaps"

    return (
        "<style>"
        f"@keyframes drawScoreRing{{from{{stroke-dashoffset:{circumference:.2f}}}to{{stroke-dashoffset:{target_offset:.2f}}}}}"
        ".ring-card{display:flex;align-items:center;gap:14px;padding:12px 16px;border-radius:12px;"
        "background:#FFFFFF;border:1px solid #E2E8F0;box-shadow:0 2px 8px rgba(15,23,42,.04);"
        "font-family:system-ui,-apple-system,sans-serif;min-height:114px;box-sizing:border-box;}"
        ".ring-svg{transform:rotate(-90deg);flex-shrink:0;}"
        ".ring-anim{animation:drawScoreRing .9s cubic-bezier(.22,1,.36,1) forwards;}"
        ".ring-label{font-size:12px;color:#64748B;margin-bottom:2px;font-weight:500;}"
        ".ring-val{font-size:24px;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;line-height:1.1;}"
        f".ring-tier{{font-size:12px;font-weight:600;color:{ring_color};margin-top:3px;}}"
        "</style>"
        '<div class="ring-card">'
        '<svg class="ring-svg" width="84" height="84" viewBox="0 0 88 88">'
        f'<circle cx="44" cy="44" r="{radius:.0f}" fill="none" stroke="#E2E8F0" stroke-width="8"/>'
        f'<circle class="ring-anim" cx="44" cy="44" r="{radius:.0f}" fill="none" stroke="{ring_color}" '
        f'stroke-width="8" stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{target_offset:.2f}"/>'
        "</svg>"
        "<div>"
        '<div class="ring-label">JD Match Score</div>'
        f'<div class="ring-val">{clamped:.1f}%</div>'
        f'<div class="ring-tier">{html.escape(tier_label)}</div>'
        "</div>"
        "</div>"
    )


def render_category_bars_html(breakdown: list[dict[str, Any]]) -> str:
    """Render smooth animated horizontal progress bars for active rubric buckets."""
    if not breakdown:
        return ""
    rows: list[str] = []
    for item in breakdown:
        pct = max(0.0, min(100.0, float(item["score_pct"])))
        color = "#059669" if pct >= 75 else ("#D97706" if pct >= 50 else "#DC2626")
        label = html.escape(str(item["label"]))
        weight = int(item["weight_pct"])
        rows.append(
            '<div class="cat-item">'
            f'<div class="cat-head"><span>{label} <small>({weight}% wt)</small></span>'
            f'<span class="cat-pct">{pct:.0f}%</span></div>'
            f'<div class="cat-track"><div class="cat-fill" style="width:{pct:.1f}%;background:{color};"></div></div>'
            "</div>"
        )
    return (
        "<style>"
        "@keyframes growBar{from{transform:scaleX(0)}to{transform:scaleX(1)}}"
        ".cat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:8px 0 14px 0;"
        "font-family:system-ui,-apple-system,sans-serif;}"
        ".cat-item{padding:11px 13px;border-radius:10px;background:#FFFFFF;border:1px solid #E2E8F0;"
        "box-shadow:0 1px 4px rgba(15,23,42,.03);}"
        ".cat-head{display:flex;justify-content:space-between;font-size:12px;color:#0F172A;margin-bottom:7px;font-weight:600;}"
        ".cat-head small{color:#64748B;font-weight:500;}"
        ".cat-pct{font-variant-numeric:tabular-nums;font-weight:700;}"
        ".cat-track{height:6px;border-radius:999px;background:#E2E8F0;overflow:hidden;}"
        ".cat-fill{height:100%;border-radius:999px;transform-origin:left;animation:growBar .65s ease-out forwards;}"
        "</style>"
        f'<div class="cat-grid">{"".join(rows)}</div>'
    )


def _to_jsonable(value: Any) -> Any:
    """Recursively convert Pydantic models inside ReviewState into plain dicts/lists."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    return value


def serialize_review_state(state: ReviewState | dict[str, Any]) -> str:
    """Serialize a completed ReviewState into pretty-printed JSON for download."""
    payload = _to_jsonable(dict(state))
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_customized_notes_markdown(
    customized_bullets: list[dict[str, Any]],
    questions: list[str],
    practice_notes: dict[int, str],
) -> str:
    """Build a downloadable Markdown file with the user's edited XYZ bullets and interview notes."""
    lines: list[str] = ["# HireLens AI — Customized Bullets & Interview Prep", ""]

    lines.append("## Customized XYZ Resume Bullets")
    lines.append("")
    if customized_bullets:
        for idx, item in enumerate(customized_bullets, start=1):
            status_tag = "Ready" if item.get("ready") else "Draft"
            lines.append(f"### Bullet {idx} ({status_tag})")
            lines.append(f"- **Original:** {item.get('original', '')}")
            lines.append(f"- **Customized XYZ:** {item.get('customized', '')}")
            lines.append("")
    else:
        lines.append("_No rewritten bullets available._")
        lines.append("")

    lines.append("## Tailored Technical Interview Prep Notes")
    lines.append("")
    if questions:
        for idx, question in enumerate(questions, start=1):
            answer = (practice_notes.get(idx) or "").strip() or "_No practice answer drafted yet._"
            lines.append(f"### Q{idx}: {question}")
            lines.append(answer)
            lines.append("")
    else:
        lines.append("_No interview questions available._")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def format_pipeline_error(exc: Exception) -> tuple[str, str]:
    """Classify a pipeline exception into a crisp headline and user recovery hint."""
    detail = f"{type(exc).__name__}: {exc}".lower()

    if is_auth_or_client_error(exc) or "is missing" in detail or "unsupported llm_provider" in detail:
        return (
            "API key authentication failed",
            (
                "Check GOOGLE_API_KEY / GROQ_API_KEY in `.env` or Streamlit Cloud Secrets, "
                "or paste your own valid free Gemini API key in the sidebar."
            ),
        )

    if any(tok in detail for tok in ("429", "rate_limit", "rate limit", "tokens per minute", "resource_exhausted", "quota")):
        return (
            "Free-tier rate limit reached (HTTP 429)",
            (
                "Temporary token/request limit hit. Wait ~10–15 seconds and click Run HireLens "
                "Review again, or supply your own Gemini API key in the sidebar."
            ),
        )

    if any(tok in detail for tok in ("503", "504", "502", "unavailable", "timeout", "timed out", "apiconnectionerror", "connecterror")):
        return (
            "Upstream AI service temporarily unavailable",
            "The model provider experienced a transient spike or timeout. Please retry in a few seconds.",
        )

    if isinstance(exc, ValueError):
        return ("Invalid input or structured output", str(exc)[:220])

    return (
        "Review pipeline encountered an unexpected error",
        "Expand the technical details below for diagnostics and try running the review again.",
    )
