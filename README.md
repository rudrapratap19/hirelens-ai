# 🔍 HireLens AI (`hirelens-ai`)

**Multi-Agent Hiring-Panel Simulator & GitHub Cross-Verifier powered by LangGraph, Pydantic v2, PyMuPDF, and Streamlit.**

- **Live App:** https://hirelens--ai.streamlit.app
- **Repository:** https://github.com/rudrapratap19/hirelens-ai
- **Stack:** Python 3.13 · LangGraph (`StateGraph`) · Pydantic v2 · PyMuPDF · `httpx` · Google Gemini + Groq (`openai/gpt-oss-120b`) · Streamlit

Most AI resume reviewers fail in three predictable ways: a single prompt gives generic praise, invents fake metrics (*"improved latency by 40%"*), and makes up arbitrary 0–100 scores. **HireLens AI** solves this by separating fact extraction, deterministic rubric scoring, public GitHub code verification, skeptical hiring-manager critique, and zero-hallucination XYZ bullet rewriting into an explicit **LangGraph `StateGraph`** backed by typed Pydantic schemas and pure-Python guardrails.

---

## Table of Contents

- [Why HireLens AI?](#why-hirelens-ai)
- [System Architecture & LangGraph Workflow](#system-architecture--langgraph-workflow)
- [Multi-Provider LLM Routing & Auto-Failover](#multi-provider-llm-routing--auto-failover)
- [Data Contracts & State Flow](#data-contracts--state-flow)
- [Core Components & Engineering Deep-Dive](#core-components--engineering-deep-dive)
  - [1. Layout-Aware PDF & Hidden Link Extraction](#1-layout-aware-pdf--hidden-link-extraction)
  - [2. Hybrid Deterministic Rubric Scoring](#2-hybrid-deterministic-rubric-scoring)
  - [3. Bounded GitHub Cross-Verifier](#3-bounded-github-cross-verifier)
  - [4. Anti-Hallucination Guardrail Loop](#4-anti-hallucination-guardrail-loop)
  - [5. Multi-User Security & Free-Tier Resilience](#5-multi-user-security--free-tier-resilience)
- [Interactive Streamlit Dashboard](#interactive-streamlit-dashboard)
- [Project Structure](#project-structure)
- [Local Quickstart](#local-quickstart)
- [Environment Variables Reference](#environment-variables-reference)
- [Testing, Linting & Calibration Evals](#testing-linting--calibration-evals)
- [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)

---

## Why HireLens AI?

| Failure Mode in Naive AI Resume Tools | How HireLens AI Solves It | Module |
| :--- | :--- | :--- |
| LLM arithmetic guesses an inconsistent score (`82%` today, `91%` tomorrow) | LLM grades each criterion (`met` / `partial` / `missing`); Python calculates normalized weighted percentage | [`src/nodes/match_node.py`](src/nodes/match_node.py) |
| Bullet rewriter invents fake percentages or user counts | Pure-Python guardrail extracts baseline numeric tokens and rejects ungrounded numbers with targeted retry feedback | [`src/nodes/guardrail.py`](src/nodes/guardrail.py) |
| Naive PDF text extractors scramble columns and miss hyperlinked icons | PyMuPDF reads with `sort=True` and inspects `page.get_links()` annotations to capture hidden GitHub URLs | [`src/tools/pdf_parser.py`](src/tools/pdf_parser.py) |
| Candidate lists skills never used in practice | Cross-verifies resume claims against top public non-fork GitHub repos and README excerpts | [`src/tools/github_client.py`](src/tools/github_client.py) |
| Single LLM outage (`503` / `429`) breaks user review | Multi-model Gemini fallback chain + automatic cross-provider failover to Groq (`openai/gpt-oss-120b`) | [`src/config.py`](src/config.py) |
| Shared `os.environ` leaks visitor API keys in multi-user web deployments | `contextvars.ContextVar` isolates per-request visitor keys across concurrent Streamlit users and parallel LangGraph threads | [`src/config.py`](src/config.py) |

---

## System Architecture & LangGraph Workflow

Built in [`src/graph.py`](src/graph.py) using LangGraph's `StateGraph(ReviewState)`. After `parse_resume`, the pipeline fans out into a **parallel superstep** (`match_jd` + conditional `inspect_github` or `skip_github`), fans back into `hiring_manager`, and enforces a **bounded self-correction cycle** between `rewrite_coach` and `guardrail_check` (`MAX_REWRITE_RETRIES = 2`).

```mermaid
flowchart TD
    Start(["Input: Resume PDF or Text + Job Description + Optional GitHub"]) --> Parse["1. parse_resume (PyMuPDF links + Fast LLM -> ParsedResume)"]

    Parse --> Match["2. match_jd (Fast LLM grades criteria + Python weighted math)"]
    Parse --> GitRouter{"route_github: github_username present?"}

    GitRouter -- "Yes" --> GitHub["3a. inspect_github (GitHub REST API + Fast LLM)"]
    GitRouter -- "No" --> SkipGit["3b. skip_github (Symmetric No-Op Branch)"]

    Match --> HM["4. hiring_manager (Reasoning LLM: vague bullets, red flags, Q1-Q5)"]
    GitHub --> HM
    SkipGit --> HM

    HM --> Rewrite["5. rewrite_coach (Reasoning LLM: XYZ format + placeholders)"]
    Rewrite --> Guard["6. guardrail_check (Pure Python numeric token validator)"]

    Guard -- "route_after_guardrail: ungrounded numbers & attempts < 2" --> Rewrite
    Guard -- "route_after_guardrail: clean OR rewrite_attempts >= 2" --> Compile["7. compile_report (Deterministic Markdown + JSON)"]
    Compile --> End(["Output: 5-Tab Streamlit Dashboard + .md / .json Downloads"])
```

### Node Execution & Data Ownership

| Stage | Node Function | Model Tier | Output Field Owned in `ReviewState` | Purpose |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `parse_resume_node` | `fast` | `parsed_resume` | Extracts factual candidate profile, skills, experience, education, links, and `detected_github_username` (`MAX_RESUME_CHARS = 15,000`). |
| **2** | `match_jd_node` | `fast` | `match_report` | Extracts JD requirements into 4 rubric buckets, cites evidence, and computes deterministic score in Python. |
| **3a** | `inspect_github_node` | `fast` | `github_report` | Fetches profile + top 5 non-fork repos via `httpx` and cross-verifies verified skills, undersold repos, and inconsistencies. |
| **3b** | `skip_github_node` | *No LLM* | `github_report = None` | Symmetric fan-in branch when no GitHub handle is supplied or detected. |
| **4** | `hiring_manager_node` | `reasoning` | `critique` | Simulates a skeptical hiring manager across `match_report` + `github_report` (vague bullets, missing metrics, red flags, up to 5 interview questions). |
| **5** | `rewrite_coach_node` | `reasoning` | `rewrites`, `rewrite_attempts` | Rewrites weak bullets into Google XYZ format (`Accomplished [X] as measured by [Y], by doing [Z]`) using `[X%]` / `[N]` placeholders instead of invented metrics. |
| **6** | `guardrail_check_node` | *Pure Python* | `guardrail_passed`, `guardrail_feedback` | Strips bracketed placeholders and blocks any numeric token absent from the original resume. |
| **7** | `compile_report_node` | *Pure Python* | `final_markdown` | Formats the final executive report combining all structured sections cleanly without calling an LLM. |

---

## Multi-Provider LLM Routing & Auto-Failover

All LLM access goes through a single factory ([`src/config.py`](src/config.py)):

```mermaid
flowchart LR
    Node["LangGraph Node calls get_llm(tier) + invoke_structured()"] --> CheckProvider{"LLM_PROVIDER"}

    CheckProvider -- "gemini (Primary)" --> KeySource{"_resolve_google_api_key()"}
    KeySource -- "Session visitor key" --> CV["ContextVar: override_google_api_key"]
    KeySource -- "Host key" --> EnvG["GOOGLE_API_KEY (.env / Secrets)"]

    CV --> GPrimary["Primary Gemini (fast: gemini-3.5-flash-lite / reasoning: gemini-3.6-flash)"]
    EnvG --> GPrimary

    GPrimary -- "Transient 503 / 429" --> GFallback["Gemini Fallbacks: GEMINI_FALLBACK_MODEL -> 3.1-flash-lite -> 3.5-flash-lite -> 3.6-flash"]
    GFallback -- "All Gemini fail & ENABLE_GROQ_FAILOVER=true" --> GroqBackup["Cross-Provider Failover: ChatGroq (openai/gpt-oss-120b, timeout=30s, max_retries=3)"]

    CheckProvider -- "groq (Manual Backup)" --> GroqPrimary["ChatGroq (openai/gpt-oss-120b, timeout=30s, max_retries=3)"]
```

### Why Groq Uses `openai/gpt-oss-120b` + `max_retries=3`
* **Schema compatibility audit:** In live schema validation across Groq's active 131K-context catalog (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, and `openai/gpt-oss-120b`), smaller models failed Groq's strict tool-calling validator on nested `ParsedResume` fields (`400 BadRequestError`), whereas **`openai/gpt-oss-120b` passed all 5 LangGraph Pydantic schemas**.
* **8,000 TPM free-tier cooldown handling:** Groq's free `on_demand` tier enforces an **8,000 Tokens-Per-Minute** window. Setting `timeout=30.0, max_retries=3` on `ChatGroq` lets the Groq SDK honor `retry-after` cooldown headers (~4–8s) during parallel fan-out calls instead of aborting on the first `429`.

---

## Data Contracts & State Flow

Every node communicates through strongly typed **Pydantic v2** schemas and LangGraph's `ReviewState` (`TypedDict`, `total=False`) in [`src/models.py`](src/models.py):

```mermaid
sequenceDiagram
    participant UI as Streamlit UI / Runner
    participant PDF as pdf_parser.py
    participant G as LangGraph StateGraph
    participant GH as GitHub REST API
    participant PY as Python Guardrail & Math

    UI->>PDF: Upload PDF bytes or paste text
    PDF-->>UI: raw_text, extracted_links, detected_github_username
    UI->>G: graph.stream(initial ReviewState)
    G->>G: parse_resume -> ParsedResume
    par Parallel Superstep
        G->>PY: match_jd -> _LLMRubricAssessment -> calculate_weighted_score() -> MatchEvaluation
    and Conditional Branch
        G->>GH: inspect_github -> top 5 non-fork repos + 1,500-char READMEs
        GH-->>G: GitHubVerification (or graceful error / skip)
    end
    G->>G: hiring_manager -> HiringManagerCritique
    loop Up to MAX_REWRITE_RETRIES = 2
        G->>G: rewrite_coach -> RewritePlan (XYZ bullets)
        G->>PY: guardrail_check -> find_ungrounded_numbers()
    end
    G->>PY: compile_report -> final_markdown
    PY-->>UI: Completed ReviewState -> 5 Dashboard Tabs & Exports
```

---

## Core Components & Engineering Deep-Dive

### 1. Layout-Aware PDF & Hidden Link Extraction
* **Module:** [`src/tools/pdf_parser.py`](src/tools/pdf_parser.py)
* Uses `pymupdf` (`fitz`) with `page.get_text("text", sort=True)` so multi-column resumes keep natural top-to-bottom, left-to-right reading order.
* Calls `page.get_links()` on every page to harvest hidden hyperlink URIs attached behind icons or label text (e.g., `"GitHub"` or `"Portfolio"`), deduplicating URLs and filtering out reserved GitHub paths (`/features`, `/topics`, `/explore`, etc.).

### 2. Hybrid Deterministic Rubric Scoring
* **Module:** [`src/nodes/match_node.py`](src/nodes/match_node.py)
* Instead of asking an LLM to invent a holistic score, the LLM grades each individual JD requirement using structured `Literal` categories and evidence quotes:
  * **Points per status:** `met = 1.0`, `partial = 0.5`, `missing = 0.0`
  * **Default category weights (`RUBRIC_WEIGHTS`):**
    * `must_have`: **50%** (`0.50`)
    * `seniority`: **25%** (`0.25`)
    * `nice_to_have`: **15%** (`0.15`)
    * `domain`: **10%** (`0.10`)
* **Normalized formula (`calculate_weighted_score`):** If a JD omits one bucket (e.g., no `domain` criteria), Python normalizes over only the active categories so the candidate is never penalized for missing buckets:

$$\text{Score (\%)} = \text{round}\left(\frac{\sum_{c \in \text{active}} \overline{s}_c \cdot w_c}{\sum_{c \in \text{active}} w_c} \times 100,\ 1\right)$$

### 3. Bounded GitHub Cross-Verifier
* **Modules:** [`src/tools/github_client.py`](src/tools/github_client.py), [`src/nodes/github_node.py`](src/nodes/github_node.py)
* Normalizes `@handle`, bare usernames, and full `https://github.com/<user>/...` URLs via `normalize_github_username()`.
* Excludes forked repositories so only authored code is evaluated.
* Caps inspection to **`MAX_REPOS_TO_INSPECT = 5`** recently updated non-fork repos and **`MAX_README_CHARS = 1,500`** characters per README to protect context budgets.
* Handles `404` usernames, `403`/`429` GitHub API rate limits, and network timeouts by returning a structured `error` string rather than crashing the graph.

### 4. Anti-Hallucination Guardrail Loop
* **Module:** [`src/nodes/guardrail.py`](src/nodes/guardrail.py)
* **Pipeline inside `find_ungrounded_numbers()`:**
  1. Normalizes comma-formatted integers (`10,000` → `10000`) in both the original resume and rewritten bullets.
  2. Extracts all numeric tokens (`35%`, `2x`, `10k`, `99.9`, etc.) and bare cores from the original resume as the allowed baseline.
  3. Strips bracketed user placeholders (`[X%]`, `[N users]`, `[10-20ms]`) from rewritten XYZ bullets before scanning.
  4. Any remaining numeric token absent from the resume sets `guardrail_passed = False` and triggers LangGraph's conditional edge back to `rewrite_coach` (up to `MAX_REWRITE_RETRIES = 2` attempts) with explicit offending-number feedback.

### 5. Multi-User Security & URL/Free-Tier Resilience
* **Context-isolated visitor keys:** `override_google_api_key` (`ContextVar[str | None]`) is set and reset around each Streamlit run in [`app.py`](app.py) (`try ... finally: override_google_api_key.reset(token)`), propagating across parallel LangGraph worker threads without mutating process-global `os.environ`.
* **Drive Link & Job Link Input Adapters ([`src/tools/url_fetcher.py`](src/tools/url_fetcher.py)):** Converts public Google Drive / Google Docs links into validated PDF bytes for `parse_resume_pdf()` (5 MB limit) and extracts clean Job Descriptions via Schema.org `JobPosting` JSON-LD + sanitized HTML fallback (2 MB limit), guarding every URL and redirect hop against SSRF (`localhost`, private CIDRs, metadata IPs).
* **Session host quota guard:** When visitors use the hosted API key without supplying their own Gemini key, runs are capped at `MAX_HOST_RUNS_PER_SESSION = 5` per browser session.
* **Input budget guard:** Resumes longer than `MAX_RESUME_CHARS = 15,000` characters are cleanly truncated with a UI warning before hitting LLM limits.

---

## Interactive Streamlit Dashboard

[`app.py`](app.py) and [`src/ui_helpers.py`](src/ui_helpers.py) render a custom-styled **light-mode** web UI featuring:
* **Quick Demo Preset:** 1-click **Load Sample Resume + JD** button in the sidebar.
* **Live 7-Stage Pipeline Stepper:** Streams `graph.stream(..., stream_mode="updates")` in real time with animated node progress bars, elapsed timer, and skeleton placeholders while processing.
* **5 Fixed-Height Scrollable Analysis Tabs:**
  1. **Executive Overview:** SVG circular score gauge (`render_score_ring_svg`), category match bars, match summary, and **Download Report (`.md`)** / **Download JSON (`.json`)** exports.
  2. **JD Scorecard:** Color-coded `met` / `partial` / `missing` badges with quoted resume evidence for every extracted requirement.
  3. **GitHub Cross-Check:** Verified skills, undersold public repositories, and resume-vs-code inconsistencies (or graceful skip/error card).
  4. **Hiring Panel & Prep:** Vague bullets, missing metrics, red flags, and an interactive **`Q1–Q5` Interview Prep Switcher** with candidate prep notes (`build_customized_notes_markdown`).
  5. **XYZ Rewriter:** Side-by-side Original vs. XYZ rewrite cards with **interactive `[placeholder]` live inputs** so candidates can fill in their real numbers (`apply_placeholders`) and preview updated bullets before exporting.

---

## Project Structure

```text
hirelens-ai/
├── api/
│   └── index.py                    # FastAPI serverless entrypoint + SSE streaming (/api/*)
├── public/
│   ├── index.html                  # Vercel CDN static SPA shell
│   ├── styles.css                  # Light-mode HireLens UI styles & animations
│   └── app.js                      # SSE stepper, 5 tabs, interactive placeholders, downloads
├── app.py                          # Optional Streamlit UI (run locally via `.[ui]`)
├── vercel.json                     # Vercel function maxDuration=60 & /api/* rewrite rules
├── .vercelignore                   # Keeps Vercel serverless bundle lean (excludes tests/caches)
├── pyproject.toml                  # Package metadata, dependencies, pytest & ruff configuration
├── requirements.txt                # Lean Vercel FastAPI + LangGraph runtime dependencies
├── requirements-streamlit.txt      # Extra Streamlit dependency for local/Streamlit Cloud UI
├── .python-version                 # Pins Python 3.13
├── .env.example                    # Safe environment variable template (copied to .env locally)
├── .gitignore                      # Excludes .env, .venv/, .streamlit/secrets.toml, caches
├── AGENTS.md                       # Project memory & learning guidelines
├── .streamlit/
│   └── config.toml                 # Light theme palette & headless server config
├── data/
│   └── fixtures/                   # Calibration fixtures (backend_ai_jd + strong/partial/weak resumes)
├── src/
│   ├── config.py                   # LLM factory (Gemini + Groq), ContextVar override, failover logic
│   ├── models.py                   # Pydantic v2 schemas & ReviewState TypedDict
│   ├── graph.py                    # StateGraph topology, edges, conditional routers, runners
│   ├── ui_helpers.py               # Pure UI formatters, SVG ring, stepper state, error classifier
│   ├── nodes/
│   │   ├── parse_node.py           # Node 1: Resume structuring
│   │   ├── match_node.py           # Node 2: Criteria grading + deterministic weighted score
│   │   ├── github_node.py          # Node 3: GitHub repo cross-verification node
│   │   ├── manager_node.py         # Node 4: Skeptical hiring-manager critique & Q1-Q5 prep
│   │   ├── rewrite_node.py         # Node 5: XYZ bullet rewriter
│   │   ├── guardrail.py            # Node 6: Pure-Python anti-hallucination validator & router
│   │   └── compile_node.py         # Node 7: Final Markdown report compiler
│   └── tools/
│       ├── pdf_parser.py           # PyMuPDF text + hyperlink extractor
│       ├── github_client.py        # Bounded httpx GitHub REST API client
│       └── url_fetcher.py          # SSRF-guarded Drive resume & Job URL fetcher
└── tests/
    ├── test_api.py                 # FastAPI endpoints, SSE streaming & partial-error tests
    ├── test_config.py              # LLM factory, host key checks, ContextVar & Groq failover tests
    ├── test_eval_suite.py          # Fixture sanity & live calibration eval (`pytest -m eval`)
    ├── test_github_verifier.py     # GitHub client & inspect_github_node unit tests
    ├── test_graph_and_guardrail.py # Full graph topology, retry loop & ContextVar propagation tests
    ├── test_pdf_parser.py          # PyMuPDF extraction & link detection tests
    ├── test_scoring.py             # Deterministic rubric weighting & normalization tests
    ├── test_ui_helpers.py          # Streamlit AppTest integration, stepper & SVG helper tests
    └── test_url_fetcher.py         # SSRF guard, Drive/Docs PDF & JSON-LD/HTML scraper tests
```

---

## Local Quickstart

### 1. Clone & Create Virtual Environment (Windows PowerShell)
```powershell
git clone https://github.com/rudrapratap19/hirelens-ai.git
cd hirelens-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
```

*(macOS / Linux equivalent: `source .venv/bin/activate` after creating `.venv`.)*

### 2. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Edit `.env` and add at least one LLM key:
- **Primary (Free Google AI Studio):** Get a key at https://aistudio.google.com/apikey and set `GOOGLE_API_KEY=...`
- **Backup / Failover (Free Groq Cloud):** Get a key at https://console.groq.com/keys and set `GROQ_API_KEY=...`
- *(Optional)* **GitHub Token:** Set a read-only `GITHUB_TOKEN=...` to raise GitHub API limits from `60/hr` to `5,000/hr`.

### 3. Run Locally (FastAPI Vercel Preview OR Streamlit UI)
```powershell
# Recommended: Vercel full-stack preview (FastAPI SSE + public/ static frontend)
.\.venv\Scripts\python.exe -m uvicorn api.index:app --reload

# Optional: Legacy Streamlit UI
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Environment Variables Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `"gemini"` | Active provider: `"gemini"` (primary) or `"groq"` (fast cloud open-weights). |
| `GOOGLE_API_KEY` | — | Google AI Studio key for Gemini models. |
| `GEMINI_FAST_MODEL` | `"gemini-3.5-flash-lite"` | Gemini model used for `parse_resume`, `match_jd`, and `inspect_github`. |
| `GEMINI_REASONING_MODEL` | `"gemini-3.6-flash"` | Gemini model used for `hiring_manager` and `rewrite_coach`. |
| `GEMINI_FALLBACK_MODEL` | `"gemini-3.5-flash-lite"` | First fallback candidate checked on transient Gemini errors. |
| `GROQ_API_KEY` | — | Groq Cloud API key (used when `LLM_PROVIDER=groq` or for auto-failover). |
| `GROQ_MODEL` | `"openai/gpt-oss-120b"` | Groq model ID used for primary/failover calls. |
| `ENABLE_GROQ_FAILOVER` | `"true"` | When `"true"` and `GROQ_API_KEY` is configured, automatically fails over from Gemini to Groq if all Gemini models fail. |
| `GITHUB_TOKEN` | `""` | Optional read-only GitHub PAT raising REST API quota from `60/hr` to `5,000/hr`. |

---

## Testing, Linting & Calibration Evals

### Offline Test Suite & Linter (Fast, Zero API Cost)
`pyproject.toml` configures `addopts = "-m 'not eval'"` so `pytest` runs all **44 offline tests** (including mocked LangGraph execution, guardrail loop tests, PDF parser checks, GitHub mocks, SSRF/URL fetcher tests, failover unit tests, and Streamlit `AppTest` UI tests):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check .
```

### Live Calibration Evaluation (`strong > partial > weak`)
Runs the complete 7-node LangGraph pipeline against `data/fixtures/` (`backend_ai_jd.txt`, `strong_match.txt`, `partial_match.txt`, `weak_mismatch.txt`) and asserts rank ordering (`strong >= 70%`, `weak <= 40%`, `strong - weak >= 30`), guardrail pass (`guardrail_passed is True`), and deliverable completeness:

```powershell
# Run against primary Gemini (+ automatic Groq failover if configured)
.\.venv\Scripts\python.exe -m pytest -m eval -v -s

# Run directly against standalone Groq (without modifying .env)
try { $env:LLM_PROVIDER='groq'; .\.venv\Scripts\python.exe -m pytest -m eval -v -s } finally { Remove-Item Env:LLM_PROVIDER -ErrorAction SilentlyContinue }
```

---

## Deploying to Vercel (Recommended — FastAPI + CDN Frontend)

1. Push your repository to GitHub (`.env`, `.venv/`, `tests/`, and `.streamlit/` are excluded by `.gitignore` and `.vercelignore`).
2. Go to [vercel.com/new](https://vercel.com/new) → **Import Git Repository** (`rudrapratap19/hirelens-ai`).
3. Leave **Framework Preset** as **Other** (Vercel automatically detects `public/` for static CDN hosting + `api/index.py` via `vercel.json` with `maxDuration: 60`).
4. Under **Environment Variables**, add:
   - `LLM_PROVIDER` = `gemini`
   - `GOOGLE_API_KEY` = `AIza...`
   - `GEMINI_FAST_MODEL` = `gemini-3.5-flash-lite`
   - `GEMINI_REASONING_MODEL` = `gemini-3.6-flash`
   - `GEMINI_FALLBACK_MODEL` = `gemini-3.5-flash-lite`
   - `GROQ_API_KEY` = `gsk_...`
   - `GROQ_MODEL` = `openai/gpt-oss-120b`
   - `ENABLE_GROQ_FAILOVER` = `true`
   - `GITHUB_TOKEN` = *(optional read-only token)*
5. Click **Deploy**! Your live app serves `/` from Vercel's CDN and streams LangGraph updates via `/api/review/stream`.

---

## Deploying to Streamlit Community Cloud (Optional)

*(Note: `main` is configured with lean `requirements.txt` for Vercel as the primary deployment. To host on Streamlit Community Cloud simultaneously, deploy Streamlit Cloud from a dedicated branch that includes `streamlit>=1.38.0` in `requirements.txt`, or retire the Streamlit Cloud instance.)*

1. Push your repository to GitHub (`.env`, `.venv/`, and `.streamlit/secrets.toml` are excluded by `.gitignore`).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing to **`app.py`** on branch **`main`**.
3. Confirm **Python version** is **`3.13`** (automatically picked up from `.python-version`).
4. Open **Manage app → Settings → Secrets** and add valid TOML values (use straight double quotes, no placeholder text):
   ```toml
   LLM_PROVIDER = "gemini"

   GOOGLE_API_KEY = "AIza..."
   GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
   GEMINI_REASONING_MODEL = "gemini-3.6-flash"
   GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite"

   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-120b"
   ENABLE_GROQ_FAILOVER = "true"

   GITHUB_TOKEN = ""
   ```
5. `_sync_streamlit_secrets_to_env()` in [`app.py`](app.py) copies `st.secrets` into `os.environ` at startup so [`src/config.py`](src/config.py) works identically in cloud and local environments.
   * **Troubleshooting `400 API_KEY_INVALID` on Streamlit Cloud:** Ensure `GOOGLE_API_KEY` and `GROQ_API_KEY` in **Secrets** contain your real `AIza...` / `gsk_...` keys (not placeholder text or nested quotes). Note that when LangChain `.with_fallbacks()` exhausts every fallback model, it surfaces the first error — so if both keys are invalid in Secrets, you will only see Gemini's `400` error.
