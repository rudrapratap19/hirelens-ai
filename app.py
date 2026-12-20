"""Interactive, animated Light-Mode Streamlit UI for HireLens AI."""

from __future__ import annotations

import html
import os
import time
from typing import Any

import streamlit as st

from src.config import (
    MAX_RESUME_CHARS,
    MAX_REWRITE_RETRIES,
    RUBRIC_WEIGHTS,
    is_host_api_key_configured,
    override_google_api_key,
)
from src.graph import build_review_graph
from src.models import ReviewState
from src.nodes.compile_node import compile_report_node
from src.tools.pdf_parser import PDFExtractionResult, parse_resume_pdf
from src.tools.url_fetcher import fetch_job_description, fetch_resume_from_url
from src.ui_helpers import (
    SAMPLE_GITHUB_USERNAME,
    SAMPLE_JOB_DESCRIPTION,
    SAMPLE_RESUME_TEXT,
    advance_pipeline_state,
    apply_placeholders,
    build_customized_notes_markdown,
    compute_category_breakdown,
    extract_placeholders,
    format_pipeline_error,
    render_category_bars_html,
    render_pipeline_stepper_html,
    render_score_ring_svg,
    render_skeleton_cards_html,
    serialize_review_state,
    summarize_node_badge,
)

MAX_HOST_RUNS_PER_SESSION = 5

st.set_page_config(
    page_title="HireLens AI — Resume & GitHub Verifier",
    page_icon="🔍",
    layout="wide",
)


def _sync_streamlit_secrets_to_env() -> None:
    """Populate missing env vars from `st.secrets` when deployed on Streamlit Cloud."""
    try:
        secrets_dict = dict(st.secrets)
    except (FileNotFoundError, KeyError, st.errors.StreamlitAPIException):
        return

    for key, value in secrets_dict.items():
        if isinstance(value, str) and not os.getenv(key):
            os.environ[key] = value


_sync_streamlit_secrets_to_env()

def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "input_mode": "Upload PDF",
        "resume_text_input": "",
        "drive_url_input": "",
        "drive_extraction": None,
        "drive_fetch_error": None,
        "jd_url_input": "",
        "jd_fetch_error": None,
        "jd_fetch_notice": None,
        "jd_input": "",
        "github_input": "",
        "pdf_sig": None,
        "pdf_extraction": None,
        "review_result": None,
        "review_elapsed": 0.0,
        "partial_error_notice": None,
        "host_runs_used": 0,
        "scorecard_filter": "All",
        "selected_q": "Q1",
        "practice_notes": {},
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def _load_demo_preset() -> None:
    st.session_state["input_mode"] = "Paste Text"
    st.session_state["resume_text_input"] = SAMPLE_RESUME_TEXT
    st.session_state["drive_url_input"] = ""
    st.session_state["drive_extraction"] = None
    st.session_state["drive_fetch_error"] = None
    st.session_state["jd_url_input"] = ""
    st.session_state["jd_fetch_error"] = None
    st.session_state["jd_fetch_notice"] = None
    st.session_state["partial_error_notice"] = None
    st.session_state["jd_input"] = SAMPLE_JOB_DESCRIPTION
    st.session_state["github_input"] = SAMPLE_GITHUB_USERNAME
    st.session_state["pdf_extraction"] = None
    st.session_state["pdf_sig"] = None


def _reset_review() -> None:
    st.session_state["review_result"] = None
    st.session_state["review_elapsed"] = 0.0
    st.session_state["partial_error_notice"] = None
    st.session_state["practice_notes"] = {}
    st.session_state["selected_q"] = "Q1"
    st.session_state["scorecard_filter"] = "All"


def _save_practice_note(q_idx: int) -> None:
    st.session_state["practice_notes"][q_idx] = st.session_state.get(
        f"practice_answer_input_{q_idx}", ""
    )


_init_session_state()

# --- Global CSS + Minimal Hero Header (combined so no empty gap sits at page top) ---
has_result = st.session_state.get("review_result") is not None
pill_cls = "live-pill ready" if has_result else "live-pill"
pill_text = "Review Ready" if has_result else "Ready for Review"

st.markdown(
    f"""
<style>
@keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(8px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"] {{ display: none !important; }}
[data-testid="stHeader"] {{
    height: 2.6rem !important;
    background: transparent !important;
}}
.stMainBlockContainer, .block-container {{
    padding-top: 2.6rem !important;
    padding-bottom: 1.5rem !important;
    max-width: 1220px;
}}
hr {{
    margin: 0.65rem 0 !important;
}}
textarea {{
    resize: none !important;
    overflow-y: auto !important;
}}
[data-testid="stSidebar"] {{
    border-right: 1px solid #E2E8F0;
}}
[data-testid="stSidebarHeader"] {{
    padding: 0.6rem 1rem 0.2rem 1rem !important;
    height: auto !important;
    min-height: 0 !important;
}}
[data-testid="stSidebarUserContent"] {{
    padding-top: 0.25rem !important;
}}
.hero-box {{
    animation: fadeSlideUp 0.45s ease-out;
    padding: 1.05rem 1.35rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #FFFFFF 0%, #EEF2FF 100%);
    border: 1px solid #C7D2FE;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.5rem;
}}
.hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}}
.hero-title {{
    margin: 0 0 0.2rem 0;
    color: #0F172A;
    font-size: 1.4rem;
    font-weight: 700;
}}
.hero-sub {{
    margin: 0;
    color: #475569;
    font-size: 0.91rem;
}}
.live-pill {{
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #475569;
}}
.live-pill.ready {{
    border-color: #6EE7B7;
    background: #ECFDF5;
    color: #047857;
}}
.kpi-card {{
    animation: fadeSlideUp 0.5s ease-out;
    padding: 0.9rem 1.05rem;
    border-radius: 12px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: border-color 0.2s ease, transform 0.2s ease;
    min-height: 114px;
    box-sizing: border-box;
}}
.kpi-card:hover {{ border-color: #A5B4FC; transform: translateY(-1px); }}
.kpi-label {{ font-size: 0.78rem; color: #64748B; margin-bottom: 0.3rem; font-weight: 500; }}
.kpi-val {{ font-size: 1.55rem; font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 0.8rem; color: #475569; margin-top: 0.25rem; }}
.guide-card {{
    padding: 0.95rem 1.05rem;
    border-radius: 12px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    min-height: 104px;
}}
.guide-step {{
    font-size: 0.75rem;
    font-weight: 700;
    color: #4F46E5;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}}
.guide-title {{ font-size: 0.96rem; font-weight: 600; color: #0F172A; margin-bottom: 0.2rem; }}
.guide-desc {{ font-size: 0.84rem; color: #475569; line-height: 1.4; }}
.status-pill {{
    display: inline-block;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}}
.pill-met {{ background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }}
.pill-partial {{ background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }}
.pill-missing {{ background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }}
[data-testid="stTabs"] [role="tablist"] {{
    gap: 6px !important;
    background: #FFFFFF !important;
    padding: 6px !important;
    border-radius: 12px !important;
    border: 1px solid #E2E8F0 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
    overflow-x: auto !important;
    overflow-y: visible !important;
    margin-top: 0.25rem !important;
}}
[data-testid="stTabs"] [role="tablist"]::after {{
    display: none !important;
}}
[data-testid="stTab"] {{
    padding: 8px 16px !important;
    height: auto !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    color: #475569 !important;
    background: transparent !important;
    box-shadow: none !important;
    outline: none !important;
    transition: all 0.2s ease !important;
}}
[data-testid="stTab"] .react-aria-SelectionIndicator {{
    display: none !important;
}}
[data-testid="stTab"]:hover,
[data-testid="stTab"][data-hovered] {{
    background: #F1F5F9 !important;
    color: #0F172A !important;
}}
[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][data-selected] {{
    background: #EEF2FF !important;
    color: #4338CA !important;
    box-shadow: 0 1px 3px rgba(79, 70, 229, 0.14) !important;
}}
[data-testid="stTab"][data-focus-visible] {{
    box-shadow: 0 0 0 2px #A5B4FC !important;
}}
[data-testid="stTabPanel"] {{
    padding-top: 0.85rem !important;
    box-shadow: none !important;
    outline: none !important;
}}
</style>
<div class="hero-box">
<div class="hero-top">
<div>
<div class="hero-title">🔍 HireLens AI</div>
<p class="hero-sub">
Multi-agent hiring panel & GitHub cross-verifier: factual PDF parsing, deterministic
rubric scoring, skeptical critique, and zero-hallucination XYZ rewrites.
</p>
</div>
<span class="{pill_cls}">{pill_text}</span>
</div>
</div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.subheader("Quick Demo")
    st.button(
        "Load Sample Resume + JD",
        on_click=_load_demo_preset,
        use_container_width=True,
        type="secondary",
    )

    st.divider()
    st.subheader("API Key & Quota")
    visitor_key = st.text_input(
        "Your Gemini API Key (optional)",
        type="password",
        key="visitor_api_key",
        help="Optional override kept only in memory for your browser session.",
    ).strip()

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if visitor_key and provider == "gemini":
        st.success("Using your session Gemini key.")
    elif is_host_api_key_configured(provider):
        remaining = max(0, MAX_HOST_RUNS_PER_SESSION - st.session_state["host_runs_used"])
        st.info(f"Host key active — **{remaining}/{MAX_HOST_RUNS_PER_SESSION}** runs left.")
    elif provider == "gemini":
        st.warning("No host Gemini key found. Paste a free Google AI Studio key above.")
    elif provider == "groq":
        st.warning("No host GROQ_API_KEY found in `.env` / Secrets.")

    st.divider()
    st.subheader("Active Stack")
    if provider == "groq":
        model_lines = f"**Model:** `{os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')}`  \n"
    else:
        failover_ready = is_host_api_key_configured("groq") and os.getenv(
            "ENABLE_GROQ_FAILOVER", "true"
        ).strip().lower() not in ("0", "false", "no", "off")
        failover_label = (
            f"Groq (`{os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')}`)"
            if failover_ready
            else "Gemini-only"
        )
        model_lines = (
            f"**Fast:** `{os.getenv('GEMINI_FAST_MODEL', 'gemini-3.5-flash-lite')}`  \n"
            f"**Reasoning:** `{os.getenv('GEMINI_REASONING_MODEL', 'gemini-3.6-flash')}`  \n"
            f"**Failover:** {failover_label}  \n"
        )
    st.caption(
        f"**Provider:** `{provider}`  \n"
        f"{model_lines}"
        f"**GitHub:** `{'Token (5,000/hr)' if os.getenv('GITHUB_TOKEN') else 'Public (60/hr)'}`"
    )

    with st.expander("How Deterministic Scoring Works"):
        st.write(
            "The active LLM grades each requirement (`met = 1.0`, `partial = 0.5`, `missing = 0.0`) "
            "and Python computes the weighted percentage:"
        )
        for bucket, weight in RUBRIC_WEIGHTS.items():
            st.write(f"- `{bucket}`: **{int(weight * 100)}%**")

# --- Equal-Height Scrollable Input Workspace ---
col_left, col_right = st.columns(2, gap="large")

resume_text = ""
extracted_links: list[str] = []

def _render_pdf_ready_preview(pdf_res: PDFExtractionResult) -> tuple[str, list[str]]:
    """Display status badge and scrollable preview for a parsed PDF resume."""
    gh_label = pdf_res.detected_github_username or "none detected"
    st.success(
        f"PDF Ready ✓ · **{pdf_res.page_count}** page(s) · "
        f"**{len(pdf_res.extracted_links)}** link(s) · GitHub: `{gh_label}`"
    )
    with st.container(height=105, border=True):
        st.caption("Extracted PDF Preview")
        st.text(pdf_res.raw_text[:2500])
    return pdf_res.raw_text, pdf_res.extracted_links


with col_left, st.container(height=445, border=True):
    st.subheader("1. Candidate Resume")
    selected_mode = st.segmented_control(
        "Resume input method",
        options=["Upload PDF", "Drive Link", "Paste Text"],
        selection_mode="single",
        required=True,
        key="input_mode",
        label_visibility="collapsed",
    )
    mode = selected_mode or "Upload PDF"

    if mode == "Upload PDF":
        uploaded = st.file_uploader(
            "Upload resume PDF (text-based PDF)",
            type=["pdf"],
            key="pdf_uploader",
        )
        if uploaded is not None:
            sig = (uploaded.name, uploaded.size)
            if st.session_state["pdf_sig"] != sig:
                try:
                    parsed_pdf = parse_resume_pdf(uploaded.getvalue())
                    st.session_state["pdf_sig"] = sig
                    st.session_state["pdf_extraction"] = parsed_pdf
                    if parsed_pdf.detected_github_username and not st.session_state["github_input"]:
                        st.session_state["github_input"] = parsed_pdf.detected_github_username
                except (ValueError, TypeError, RuntimeError, OSError) as exc:
                    st.session_state["pdf_extraction"] = None
                    st.error(f"Could not read PDF: {exc}")

            pdf_res = st.session_state.get("pdf_extraction")
            if pdf_res is not None:
                resume_text, extracted_links = _render_pdf_ready_preview(pdf_res)
        else:
            st.caption(
                "Drop a text-based PDF here, or switch to **Drive Link** / **Paste Text** or "
                "click **Load Sample Resume + JD** in the sidebar."
            )
    elif mode == "Drive Link":
        drive_col_url, drive_col_btn = st.columns([3.5, 1.3], vertical_alignment="bottom")
        with drive_col_url:
            drive_url = st.text_input(
                "Google Drive / Docs PDF Link",
                key="drive_url_input",
                placeholder="https://drive.google.com/file/d/.../view?usp=sharing",
            )
        with drive_col_btn:
            fetch_drive_clicked = st.button(
                "Fetch PDF", key="fetch_drive_btn", use_container_width=True
            )

        if fetch_drive_clicked:
            with st.spinner("Downloading & parsing resume PDF..."):
                drive_res = fetch_resume_from_url(drive_url)
            if drive_res.error or drive_res.extraction is None:
                st.session_state["drive_extraction"] = None
                st.session_state["drive_fetch_error"] = (
                    drive_res.error or "Could not extract resume PDF."
                )
            else:
                st.session_state["drive_fetch_error"] = None
                st.session_state["drive_extraction"] = drive_res.extraction
                if (
                    drive_res.extraction.detected_github_username
                    and not st.session_state["github_input"]
                ):
                    st.session_state["github_input"] = (
                        drive_res.extraction.detected_github_username
                    )

        if st.session_state.get("drive_fetch_error"):
            st.error(st.session_state["drive_fetch_error"])

        drive_pdf = st.session_state.get("drive_extraction")
        if drive_pdf is not None:
            resume_text, extracted_links = _render_pdf_ready_preview(drive_pdf)
        elif not st.session_state.get("drive_fetch_error"):
            st.caption(
                "Share your Drive file or Google Doc as **Anyone with the link can view**, "
                "paste the link above, and click **Fetch PDF**."
            )
    else:
        resume_text = st.text_area(
            "Paste resume text",
            height=290,
            key="resume_text_input",
            placeholder="Paste candidate resume text here...",
            label_visibility="collapsed",
        )

with col_right, st.container(height=445, border=True):
    st.subheader("2. Target Role & GitHub")
    jd_col_url, jd_col_btn = st.columns([3.5, 1.3], vertical_alignment="bottom")
    with jd_col_url:
        jd_url = st.text_input(
            "Job Posting URL (optional)",
            key="jd_url_input",
            placeholder="https://boards.greenhouse.io/... or company careers URL",
        )
    with jd_col_btn:
        fetch_jd_clicked = st.button(
            "Fetch JD", key="fetch_jd_btn", use_container_width=True
        )

    if fetch_jd_clicked:
        with st.spinner("Fetching job description..."):
            jd_res = fetch_job_description(jd_url)
        if jd_res.error or not jd_res.text:
            st.session_state["jd_fetch_error"] = jd_res.error or "Could not extract job text."
            st.session_state["jd_fetch_notice"] = None
        else:
            st.session_state["jd_fetch_error"] = None
            method_label = (
                "structured JobPosting JSON-LD"
                if jd_res.extraction_method == "jsonld"
                else (
                    "Next.js job metadata"
                    if jd_res.extraction_method == "nextdata"
                    else (
                        "structured ATS job API"
                        if jd_res.extraction_method == "api"
                        else "cleaned webpage text"
                    )
                )
            )
            st.session_state["jd_fetch_notice"] = (
                f"Fetched via {method_label} ({len(jd_res.text):,} chars) — review or edit below."
            )
            st.session_state["jd_input"] = jd_res.text

    if st.session_state.get("jd_fetch_error"):
        st.error(st.session_state["jd_fetch_error"])
    elif st.session_state.get("jd_fetch_notice"):
        st.caption(st.session_state["jd_fetch_notice"])

    job_description = st.text_area(
        "Target Job Description",
        height=160,
        key="jd_input",
        placeholder="Paste the job description requirements here, or fetch from a link above...",
    )
    github_override = st.text_input(
        "GitHub Username (optional)",
        key="github_input",
        placeholder="e.g., octocat (auto-filled from PDF if detected)",
    )

# --- Visible Action Row (Never Overlapped by Top Bar) ---
if has_result:
    act_run, act_reset = st.columns([4, 1])
    with act_run:
        run_clicked = st.button(
            "🚀 Run HireLens Review", type="primary", use_container_width=True
        )
    with act_reset:
        st.button("↺ New Review", on_click=_reset_review, use_container_width=True)
else:
    run_clicked = st.button(
        "🚀 Run HireLens Review", type="primary", use_container_width=True
    )

stepper_slot = st.empty()
skeleton_slot = st.empty()

if run_clicked:
    if not resume_text.strip():
        st.error("Please upload a PDF, fetch a Drive link, or paste resume text first.")
    elif not job_description.strip():
        st.error("Please paste a target Job Description.")
    elif (
        provider in ("gemini", "groq")
        and not (visitor_key and provider == "gemini")
        and is_host_api_key_configured(provider)
        and st.session_state["host_runs_used"] >= MAX_HOST_RUNS_PER_SESSION
    ):
        if provider == "gemini":
            st.error(
                "Demo run limit reached for this session. Paste your own free Gemini API key "
                "in the sidebar to continue running reviews."
            )
        else:
            st.error("Demo run limit reached for this session on the host Groq key.")
    else:
        trimmed_resume = resume_text.strip()
        if len(trimmed_resume) > MAX_RESUME_CHARS:
            st.warning(
                f"Resume exceeded {MAX_RESUME_CHARS:,} characters and was trimmed to protect "
                "free-tier token limits."
            )
            trimmed_resume = trimmed_resume[:MAX_RESUME_CHARS]

        initial_state: ReviewState = {
            "raw_resume_text": trimmed_resume,
            "extracted_links": extracted_links,
            "job_description": job_description,
            "github_username": github_override.strip() or None,
            "rewrite_attempts": 0,
        }
        accumulated: dict[str, Any] = dict(initial_state)
        completed: set[str] = set()
        skipped: set[str] = set()
        active: set[str] = {"parse_resume"}
        node_notes: dict[str, str] = {}
        node_durations: dict[str, float] = {}

        start_time = time.perf_counter()
        last_tick = start_time

        with stepper_slot:
            st.html(
                render_pipeline_stepper_html(
                    completed=completed,
                    skipped=skipped,
                    active=active,
                    elapsed=0.0,
                )
            )
        with skeleton_slot:
            st.html(render_skeleton_cards_html())

        token = override_google_api_key.set(visitor_key or None)
        try:
            graph = build_review_graph()
            for event in graph.stream(initial_state, stream_mode="updates"):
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

                with stepper_slot:
                    st.html(
                        render_pipeline_stepper_html(
                            completed=completed,
                            skipped=skipped,
                            active=active,
                            node_notes=node_notes,
                            node_durations=node_durations,
                            retry_count=int(accumulated.get("rewrite_attempts", 0)),
                            elapsed=now - start_time,
                        )
                    )

            elapsed = time.perf_counter() - start_time
            skeleton_slot.empty()
            if provider in ("gemini", "groq") and not (visitor_key and provider == "gemini"):
                st.session_state["host_runs_used"] += 1
            st.session_state["review_result"] = accumulated
            st.session_state["review_elapsed"] = elapsed
            st.session_state["partial_error_notice"] = None
            st.session_state["practice_notes"] = {}
            st.session_state["selected_q"] = "Q1"
            st.toast(f"HireLens AI review complete in {elapsed:.1f}s!", icon="✅")
        except Exception as exc:  # noqa: BLE001 - UI boundary prevents raw traceback crash
            elapsed = time.perf_counter() - start_time
            skeleton_slot.empty()
            failed_stages = set(active) if active else {"parse_resume"}
            active.clear()
            with stepper_slot:
                st.html(
                    render_pipeline_stepper_html(
                        completed=completed,
                        skipped=skipped,
                        active=active,
                        failed=failed_stages,
                        node_notes=node_notes,
                        node_durations=node_durations,
                        retry_count=int(accumulated.get("rewrite_attempts", 0)),
                        elapsed=elapsed,
                    )
                )

            headline, hint = format_pipeline_error(exc)
            st.error(f"**{headline}** — {hint}")
            with st.expander("Technical error details"):
                st.code(str(exc)[:800])

            if accumulated.get("match_report") is not None:
                if not accumulated.get("final_markdown"):
                    accumulated.update(compile_report_node(accumulated))
                st.session_state["review_result"] = accumulated
                st.session_state["review_elapsed"] = elapsed
                st.session_state["partial_error_notice"] = (
                    "Showing partial results completed before the pipeline stopped "
                    "(some downstream tabs may be incomplete)."
                )
        finally:
            override_google_api_key.reset(token)

# --- Empty State Guide (Before First Review) ---
result: dict[str, Any] | None = st.session_state.get("review_result")
if not result and not run_clicked:
    g1, g2, g3 = st.columns(3)
    with g1:
        st.html(
            '<div class="guide-card">'
            '<div class="guide-step">Step 1 · Deterministic Match</div>'
            '<div class="guide-title">Weighted JD Rubric</div>'
            '<div class="guide-desc">Grades each requirement with evidence and computes exact weighted math in Python.</div>'
            "</div>"
        )
    with g2:
        st.html(
            '<div class="guide-card">'
            '<div class="guide-step">Step 2 · Real Evidence</div>'
            '<div class="guide-title">GitHub + Skeptical Critique</div>'
            '<div class="guide-desc">Cross-checks public repos, flags vague claims, and drafts 5 tailored interview questions.</div>'
            "</div>"
        )
    with g3:
        st.html(
            '<div class="guide-card">'
            '<div class="guide-step">Step 3 · Zero Hallucinations</div>'
            '<div class="guide-title">Guarded XYZ Rewrites</div>'
            '<div class="guide-desc">Rewrites bullets into XYZ format using [placeholders]—verified by a Python guardrail loop.</div>'
            "</div>"
        )

# --- Interactive Results Dashboard ---
if result:
    if st.session_state.get("partial_error_notice"):
        st.warning(st.session_state["partial_error_notice"])
    match_report = result.get("match_report")
    github_report = result.get("github_report")
    critique = result.get("critique")
    rewrites = result.get("rewrites") or []
    guardrail_passed = result.get("guardrail_passed", True)
    attempts = result.get("rewrite_attempts", 0)
    elapsed = st.session_state.get("review_elapsed", 0.0)

    st.divider()

    # Animated KPI Strip (SVG Ring + Equal-Height Light Cards)
    k1, k2, k3, k4 = st.columns([1.35, 1, 1, 1])
    with k1:
        if match_report is not None:
            st.html(render_score_ring_svg(match_report.weighted_score_pct))
        else:
            st.html('<div class="kpi-card"><div class="kpi-label">JD Match Score</div><div class="kpi-val">N/A</div></div>')

    with k2:
        if match_report is not None:
            met_count = sum(1 for c in match_report.criteria if c.status == "met")
            partial_count = sum(1 for c in match_report.criteria if c.status == "partial")
            total_count = len(match_report.criteria)
            sub_txt = f"{partial_count} partial · {total_count - met_count - partial_count} missing"
            val_txt = f"{met_count} / {total_count}"
        else:
            val_txt, sub_txt = "N/A", "No criteria"
        st.html(
            f'<div class="kpi-card"><div class="kpi-label">Requirements Met</div>'
            f'<div class="kpi-val">{val_txt}</div><div class="kpi-sub">{sub_txt}</div></div>'
        )

    with k3:
        guard_txt = "Verified Clean" if guardrail_passed else "Check Warnings"
        guard_color = "#059669" if guardrail_passed else "#D97706"
        st.html(
            f'<div class="kpi-card"><div class="kpi-label">Truthfulness Guardrail</div>'
            f'<div class="kpi-val" style="color:{guard_color};font-size:1.3rem;">{guard_txt}</div>'
            f'<div class="kpi-sub">{attempts}/{MAX_REWRITE_RETRIES} rewrite attempt(s)</div></div>'
        )

    with k4:
        st.html(
            f'<div class="kpi-card"><div class="kpi-label">Pipeline Runtime</div>'
            f'<div class="kpi-val">{elapsed:.1f}s</div>'
            f'<div class="kpi-sub">Provider: {html.escape(provider)}</div></div>'
        )

    tab_score, tab_hm, tab_rewrite, tab_gh, tab_export = st.tabs(
        [
            "📊 Scorecard",
            "🧐 Hiring Manager",
            "✍️ XYZ Rewriter",
            "🐙 GitHub Verifier",
            "📄 Report & Export",
        ]
    )

    # --- Tab 1: Interactive Scorecard (Fixed Scrollable Evidence) ---
    with tab_score:
        if match_report is None:
            st.info("No match evaluation available.")
        else:
            st.write(match_report.summary)
            breakdown = compute_category_breakdown(match_report)
            if breakdown:
                st.markdown("#### Category Breakdown")
                st.html(render_category_bars_html(breakdown))

            st.markdown("#### Requirement Evidence")
            selected_filter = st.segmented_control(
                "Filter requirements",
                options=["All", "Met", "Partial", "Missing"],
                selection_mode="single",
                required=True,
                key="scorecard_filter",
                label_visibility="collapsed",
            )
            active_filter = (selected_filter or "All").lower()
            filtered = [
                c
                for c in match_report.criteria
                if active_filter == "all" or c.status == active_filter
            ]

            with st.container(height=380, border=False):
                if not filtered:
                    st.info(f"No criteria with status `{active_filter.upper()}`.")
                else:
                    for item in filtered:
                        pill_cls = f"pill-{item.status}"
                        with st.container(border=True):
                            top_l, top_r = st.columns([5, 1])
                            top_l.markdown(f"**{item.requirement}**  \n`{item.category}`")
                            top_r.markdown(
                                f'<span class="status-pill {pill_cls}">{item.status.upper()}</span>',
                                unsafe_allow_html=True,
                            )
                            st.caption(f"Evidence: {item.evidence}")

    # --- Tab 2: Hiring Manager (Equal Scrollable Cards + Fixed Q1-Q5 Switcher) ---
    with tab_hm:
        if critique is None:
            st.info("No hiring manager critique available.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1, st.container(height=240, border=True):
                st.markdown("#### Vague Bullets")
                for b in critique.vague_bullets or ["None flagged."]:
                    st.markdown(f"- {b}")
            with c2, st.container(height=240, border=True):
                st.markdown("#### Missing Metrics")
                for m in critique.missing_metrics or ["None flagged."]:
                    st.markdown(f"- {m}")
            with c3, st.container(height=240, border=True):
                st.markdown("#### Red Flags")
                for rf in critique.red_flags or ["None flagged."]:
                    st.markdown(f"- {rf}")

            questions = critique.interview_questions
            st.markdown("#### Tailored Technical Interview Prep")
            if not questions:
                st.info("No interview questions generated.")
            else:
                q_labels = [f"Q{i}" for i in range(1, len(questions) + 1)]
                if st.session_state.get("selected_q") not in q_labels:
                    st.session_state["selected_q"] = q_labels[0]

                practiced_count = sum(
                    1
                    for i in range(1, len(questions) + 1)
                    if (st.session_state["practice_notes"].get(i) or "").strip()
                )
                st.progress(
                    practiced_count / len(questions),
                    text=f"Interview Prep Progress: {practiced_count} / {len(questions)} drafted",
                )

                chosen_q = (
                    st.segmented_control(
                        "Select question",
                        options=q_labels,
                        selection_mode="single",
                        required=True,
                        key="selected_q",
                        label_visibility="collapsed",
                    )
                    or q_labels[0]
                )
                q_idx = q_labels.index(chosen_q) + 1
                with st.container(border=True):
                    st.markdown(f"**{chosen_q}: {questions[q_idx - 1]}**")
                    st.text_area(
                        "Draft your practice answer (STAR / technical depth):",
                        value=st.session_state["practice_notes"].get(q_idx, ""),
                        key=f"practice_answer_input_{q_idx}",
                        on_change=_save_practice_note,
                        args=(q_idx,),
                        height=135,
                        placeholder="Outline architecture, trade-offs, and measurable outcomes...",
                    )

    # --- Tab 3: Interactive XYZ Rewriter (Fixed Scrollable Panel) ---
    customized_bullets: list[dict[str, Any]] = []
    with tab_rewrite:
        if not guardrail_passed:
            st.warning(
                "Some rewritten bullets still contained unverified numbers after max retries. "
                "Verify every metric below before adding to your resume."
            )
        if not rewrites:
            st.info("No resume bullets were available to rewrite.")
        else:
            applied_count = sum(
                1
                for i in range(1, len(rewrites) + 1)
                if st.session_state.get(f"bullet_done_{i}", False)
            )
            st.progress(
                applied_count / len(rewrites),
                text=f"Bullet Polish Tracker: {applied_count} / {len(rewrites)} marked ready",
            )

            with st.container(height=480, border=False):
                for idx, item in enumerate(rewrites, start=1):
                    with st.container(border=True):
                        hdr_l, hdr_r = st.columns([5, 1])
                        hdr_l.markdown(f"**Bullet {idx}**")
                        is_ready = hdr_r.checkbox("Ready", key=f"bullet_done_{idx}")

                        orig_col, new_col = st.columns(2)
                        orig_col.caption("Original Bullet")
                        orig_col.write(item.original_bullet)
                        new_col.caption("Truthful XYZ Draft")
                        new_col.write(item.rewritten_xyz)

                        st.caption(f"Prompt for real impact data: *{item.missing_info_prompt}*")
                        placeholders = extract_placeholders(item.rewritten_xyz)
                        replacements: dict[str, str] = {}
                        if placeholders:
                            for row_start in range(0, len(placeholders), 2):
                                row_phs = placeholders[row_start : row_start + 2]
                                p_cols = st.columns(len(row_phs))
                                for offset, (p_col, ph) in enumerate(
                                    zip(p_cols, row_phs, strict=False)
                                ):
                                    p_idx = row_start + offset
                                    val = p_col.text_input(
                                        f"Fill {ph}",
                                        key=f"ph_{idx}_{p_idx}",
                                        placeholder=f"Replace {ph}",
                                    )
                                    replacements[ph] = val
                            customized = apply_placeholders(item.rewritten_xyz, replacements)
                        else:
                            customized = st.text_input(
                                "Customize bullet before copying",
                                value=item.rewritten_xyz,
                                key=f"custom_bullet_{idx}",
                            )
                        customized_bullets.append(
                            {
                                "original": item.original_bullet,
                                "customized": customized,
                                "ready": is_ready,
                            }
                        )
                        st.caption("Copy-ready bullet:")
                        st.code(customized, language=None)

    # --- Tab 4: GitHub Verifier (Equal Scrollable Cards) ---
    with tab_gh:
        if github_report is None:
            st.info(
                "No GitHub username was provided or detected on the resume. "
                "Add a GitHub handle in the input panel above to run repository cross-verification."
            )
        else:
            st.markdown(f"#### Inspected Profile: `@{github_report.username}`")
            if github_report.analyzed_repos:
                st.write(
                    "**Analyzed Public Repos:** "
                    + " · ".join(f"`{repo}`" for repo in github_report.analyzed_repos)
                )
            g1, g2, g3 = st.columns(3)
            with g1, st.container(height=240, border=True):
                st.markdown("##### Verified Skills")
                for sk in github_report.verified_skills or ["None matched publicly"]:
                    st.markdown(f"- {sk}")
            with g2, st.container(height=240, border=True):
                st.markdown("##### Undersold Projects")
                for up in github_report.undersold_projects or ["None spotted"]:
                    st.markdown(f"- {up}")
            with g3, st.container(height=240, border=True):
                st.markdown("##### Gaps & Notes")
                for inc in github_report.inconsistencies or ["No inconsistencies flagged"]:
                    st.markdown(f"- {inc}")

    # --- Tab 5: Full Report & Export (Scrollable Document Viewer) ---
    with tab_export:
        final_md = result.get("final_markdown") or ""
        json_str = serialize_review_state(result)
        custom_md = build_customized_notes_markdown(
            customized_bullets=customized_bullets,
            questions=critique.interview_questions if critique else [],
            practice_notes=st.session_state.get("practice_notes", {}),
        )
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "⬇️ Report (.md)",
            data=final_md,
            file_name="hirelens_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        d2.download_button(
            "⬇️ Structured Data (.json)",
            data=json_str,
            file_name="hirelens_report.json",
            mime="application/json",
            use_container_width=True,
        )
        d3.download_button(
            "⬇️ My Bullets & Prep (.md)",
            data=custom_md,
            file_name="hirelens_customized_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )
        preview_choice = st.radio(
            "Preview Deliverable",
            ["📄 Full Report", "📝 My Bullets & Prep", "🧾 Structured JSON"],
            horizontal=True,
            label_visibility="collapsed",
            key="export_preview_doc",
        )
        with st.container(height=480, border=True):
            if preview_choice == "📝 My Bullets & Prep":
                st.markdown(custom_md)
            elif preview_choice == "🧾 Structured JSON":
                st.code(json_str, language="json")
            else:
                st.markdown(final_md)
