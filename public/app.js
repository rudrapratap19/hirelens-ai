/* HireLens AI — Vercel Static CDN Frontend (SSE + Interactive Dashboard) */

const PIPELINE_STAGES = [
  ["parse_resume", "Parse"],
  ["match_jd", "JD Match"],
  ["github_branch", "GitHub"],
  ["hiring_manager", "Manager"],
  ["rewrite_coach", "Rewriter"],
  ["guardrail_check", "Guardrail"],
  ["compile_report", "Compile"],
];

const PLACEHOLDER_RE = /\[[^\]]+\]/g;

const FALLBACK_DEMO = {
  resume_text: `Alex Rivera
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
Python, FastAPI, PostgreSQL, Docker, Redis, Git, Pytest, REST APIs`,
  job_description: `Senior Python Backend Engineer (AI Platform)

Requirements:
- Must have 4+ years of production Python backend experience (FastAPI or Django).
- Strong PostgreSQL query optimization and schema design experience.
- Experience deploying containerized workloads with Docker and Kubernetes.
- Experience designing LLM / agentic workflows (LangGraph or LangChain) is a strong plus.
- Proven track record of measurable latency or reliability improvements in production systems.`,
  github_username: "octocat",
};

const state = {
  health: null,
  inputMode: "Upload PDF",
  uploadExtraction: null,
  driveExtraction: null,
  reviewResult: null,
  categoryBreakdown: [],
  elapsed: 0,
  provider: "gemini",
  partialNotice: null,
  scorecardFilter: "All",
  selectedQ: 1,
  practiceNotes: {},
  placeholderValues: {},
  activeTab: "scorecard",
  exportDoc: "report",
  exportMode: "formatted",
  autoFilledGithub: "",
  inputsCollapsed: false,
  isRunning: false,
  hostRunsUsed: 0,
};

let lastFocusedBeforeModal = null;

async function readJsonSafe(res) {
  const raw = await res.text();
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return { detail: `Server returned HTTP ${res.status} (${raw.slice(0, 120).replace(/<[^>]+>/g, " ").trim() || "non-JSON response"}).` };
  }
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(message) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.classList.add("is-visible");
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => toast.classList.remove("is-visible"), 3500);
}

function extractPlaceholders(text) {
  const seen = new Set();
  const matches = String(text || "").match(PLACEHOLDER_RE) || [];
  const out = [];
  for (const m of matches) {
    if (!seen.has(m)) {
      seen.add(m);
      out.push(m);
    }
  }
  return out;
}

function applyPlaceholders(text, replacements) {
  let out = String(text || "");
  for (const [ph, val] of Object.entries(replacements || {})) {
    const cleaned = String(val || "").trim();
    if (cleaned) {
      out = out.split(ph).join(cleaned);
    }
  }
  return out;
}

function getActiveResumeInput() {
  if (state.inputMode === "Upload PDF") {
    return {
      text: state.uploadExtraction?.raw_text || "",
      links: state.uploadExtraction?.extracted_links || [],
    };
  }
  if (state.inputMode === "Drive Link") {
    return {
      text: state.driveExtraction?.raw_text || "",
      links: state.driveExtraction?.extracted_links || [],
    };
  }
  return {
    text: document.getElementById("resume-text-input").value || "",
    links: [],
  };
}

function renderQuotaAndStack() {
  const health = state.health;
  if (!health) return;

  const visitorKey = (document.getElementById("visitor-key-input").value || "").trim();
  const quotaBox = document.getElementById("quota-box");
  const provider = health.provider || "gemini";

  if (visitorKey && provider === "gemini") {
    quotaBox.className = "quota-box success";
    quotaBox.textContent = "Using your session Gemini key.";
  } else if (health.host_key_configured) {
    const left = Math.max(0, (health.max_host_runs || 5) - state.hostRunsUsed);
    quotaBox.className = "quota-box";
    quotaBox.innerHTML = `Host key active — <strong>${left}/${health.max_host_runs || 5}</strong> runs left.`;
  } else if (provider === "groq") {
    quotaBox.className = "quota-box warn";
    quotaBox.textContent = "No host GROQ_API_KEY configured in Vercel Env.";
  } else {
    quotaBox.className = "quota-box warn";
    quotaBox.textContent = "No host Gemini key found. Paste a free Google AI Studio key above.";
  }

  const models = health.models || {};
  let modelLines = "";
  if (provider === "groq") {
    modelLines = `<div><strong>Model:</strong> <code>${escapeHtml(models.model || "openai/gpt-oss-120b")}</code></div>`;
  } else {
    const failoverLabel = health.failover_ready
      ? `Groq (<code>${escapeHtml(models.failover_model || "openai/gpt-oss-120b")}</code>)`
      : "Gemini-only";
    modelLines = `
      <div><strong>Fast:</strong> <code>${escapeHtml(models.fast || "gemini-3.5-flash-lite")}</code></div>
      <div><strong>Reasoning:</strong> <code>${escapeHtml(models.reasoning || "gemini-3.6-flash")}</code></div>
      <div><strong>Failover:</strong> ${failoverLabel}</div>
    `;
  }
  const ghRate = health.github_token_configured ? "Token (5,000/hr)" : "Public (60/hr)";
  document.getElementById("active-stack").innerHTML = `
    <div><strong>Provider:</strong> <code>${escapeHtml(provider)}</code></div>
    ${modelLines}
    <div><strong>GitHub:</strong> <code>${escapeHtml(ghRate)}</code></div>
  `;

  if (health.rubric_weights) {
    const list = document.getElementById("rubric-weights-list");
    list.innerHTML = Object.entries(health.rubric_weights)
      .map(([k, w]) => `<li><code>${escapeHtml(k)}</code>: <strong>${Math.round(w * 100)}%</strong></li>`)
      .join("");
  }
}

async function fetchHealthWithRetry(attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i += 1) {
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    const timer = controller ? window.setTimeout(() => controller.abort(), 10000) : null;
    try {
      const res = await fetch("/api/health", controller ? { signal: controller.signal } : undefined);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await readJsonSafe(res);
      if (data?.status !== "ok") {
        throw new Error(data?.detail || "Invalid /api/health response");
      }
      return data;
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => window.setTimeout(r, 700));
      }
    } finally {
      if (timer !== null) window.clearTimeout(timer);
    }
  }
  throw lastErr || new Error("Health check failed");
}

async function loadHealth() {
  const quotaBox = document.getElementById("quota-box");
  const stackBox = document.getElementById("active-stack");
  try {
    const data = await fetchHealthWithRetry(3);
    state.health = data;
    state.provider = state.health.provider || "gemini";
    state.hostRunsUsed = Number(state.health.host_runs_used || 0);
    renderQuotaAndStack();
    updateResumeCharCounter();
  } catch (err) {
    const detail = err?.name === "AbortError" ? "Request timed out" : (err?.message || "Unavailable");
    if (quotaBox) {
      quotaBox.className = "quota-box warn";
      quotaBox.textContent = `Could not reach /api/health (${detail}).`;
    }
    if (stackBox) {
      stackBox.innerHTML = `
        <div class="muted-caption" style="margin-bottom:0.45rem;">Backend status unavailable (${escapeHtml(detail)}).</div>
        <button type="button" class="btn btn-secondary btn-compact" id="retry-health-btn">↻ Retry Connection</button>
      `;
      document.getElementById("retry-health-btn")?.addEventListener("click", () => {
        if (quotaBox) {
          quotaBox.className = "quota-box";
          quotaBox.textContent = "Checking server status...";
        }
        stackBox.textContent = "Loading...";
        loadHealth();
      });
    }
  }
}

function updateResumeCharCounter() {
  const el = document.getElementById("resume-char-count");
  if (!el) return;
  const maxChars = Number(state.health?.max_resume_chars || 12000);
  const len = getActiveResumeInput().text.trim().length;
  const isOver = len > maxChars;
  el.classList.toggle("warn", isOver);
  el.textContent = isOver
    ? `${len.toLocaleString()} / ${maxChars.toLocaleString()} chars (excess will be trimmed on run)`
    : `${len.toLocaleString()} / ${maxChars.toLocaleString()} chars`;
}

function renderFetchProgressHtml(label) {
  return `
    <div class="fetch-progress" role="status" aria-live="polite">
      <div class="fetch-progress-head">
        <span class="mini-spinner" aria-hidden="true"></span>
        <span>${escapeHtml(label)}</span>
      </div>
      <div class="fetch-shimmer-track"><div class="fetch-shimmer-bar"></div></div>
    </div>
  `;
}

function updateGithubInputLink() {
  const ghInput = document.getElementById("github-input");
  const linkEl = document.getElementById("github-input-link");
  if (!ghInput || !linkEl) return;
  const url = buildGithubUrl(ghInput.value);
  if (url) {
    linkEl.href = url;
    linkEl.classList.remove("hidden");
  } else {
    linkEl.removeAttribute("href");
    linkEl.classList.add("hidden");
  }
}

function maybeAutoFillGithub(detectedUsername) {
  const ghInput = document.getElementById("github-input");
  if (detectedUsername && !ghInput.value.trim()) {
    ghInput.value = detectedUsername;
    state.autoFilledGithub = detectedUsername;
  }
  updateGithubInputLink();
}

function clearResumeSource(sourceType) {
  if (state.isRunning) return;
  if (sourceType === "upload") {
    state.uploadExtraction = null;
    const pdfInput = document.getElementById("pdf-file-input");
    if (pdfInput) pdfInput.value = "";
    renderPdfReadyBanner("upload-status-area", "upload-hint", null, "upload");
  } else if (sourceType === "drive") {
    state.driveExtraction = null;
    document.getElementById("drive-url-input").value = "";
    renderPdfReadyBanner("drive-status-area", "drive-hint", null, "drive");
  }
  const ghInput = document.getElementById("github-input");
  if (state.autoFilledGithub && ghInput && ghInput.value.trim() === state.autoFilledGithub) {
    ghInput.value = "";
    state.autoFilledGithub = "";
  }
  updateGithubInputLink();
  updateResumeCharCounter();
}

function renderPdfReadyBanner(containerId, hintId, pdfRes, sourceType) {
  const container = document.getElementById(containerId);
  const hint = document.getElementById(hintId);
  const dropzone = sourceType === "upload" ? document.getElementById("pdf-dropzone") : null;
  if (!pdfRes) {
    container.innerHTML = "";
    hint?.classList.remove("hidden");
    dropzone?.classList.remove("hidden");
    return;
  }
  hint?.classList.add("hidden");
  dropzone?.classList.add("hidden");
  const ghUser = pdfRes.detected_github_username;
  const ghUrl = ghUser ? buildGithubUrl(ghUser) : null;
  const ghHtml = ghUrl
    ? `<a class="gh-profile-link" href="${ghUrl}" target="_blank" rel="noopener noreferrer"><code>${escapeHtml(ghUser)}</code> ↗</a>`
    : `<code>${escapeHtml(ghUser || "none detected")}</code>`;
  const preview = (pdfRes.raw_text || "").slice(0, 2500);
  container.innerHTML = `
    <div class="alert alert-success pdf-ready-row">
      <span class="pdf-ready-meta">
        PDF Ready ✓ · <strong>${Number(pdfRes.page_count || 1)}</strong> page(s) ·
        <strong>${(pdfRes.extracted_links || []).length}</strong> link(s) ·
        GitHub: ${ghHtml}
      </span>
      <button type="button" class="btn btn-secondary btn-compact clear-resume-btn" title="Clear extracted PDF">✕ Clear</button>
    </div>
    <div class="preview-box">${escapeHtml(preview)}</div>
  `;
  container.querySelector(".clear-resume-btn")?.addEventListener("click", () => {
    clearResumeSource(sourceType);
  });
}

async function handlePdfUpload(file) {
  if (!file || state.isRunning) return;
  const fileInput = document.getElementById("pdf-file-input");
  const dropzone = document.getElementById("pdf-dropzone");
  const statusArea = document.getElementById("upload-status-area");
  const maxBytes = Number(state.health?.max_pdf_bytes || 4 * 1024 * 1024);
  if (file.size > maxBytes) {
    state.uploadExtraction = null;
    document.getElementById("upload-hint").classList.add("hidden");
    statusArea.innerHTML = `<div class="alert alert-error" style="margin-top:0.5rem;">PDF exceeds the ${Math.round(maxBytes / (1024 * 1024))} MB upload limit.</div>`;
    if (fileInput) fileInput.value = "";
    updateResumeCharCounter();
    return;
  }

  document.getElementById("upload-hint")?.classList.add("hidden");
  dropzone?.classList.add("is-disabled");
  statusArea.innerHTML = renderFetchProgressHtml("Parsing PDF layout & hyperlinks...");
  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/api/parse-pdf", { method: "POST", body: form });
    const data = await readJsonSafe(res);
    if (!res.ok) throw new Error(data.detail || "Could not read PDF.");

    state.uploadExtraction = data;
    renderPdfReadyBanner("upload-status-area", "upload-hint", data, "upload");
    maybeAutoFillGithub(data.detected_github_username);
  } catch (err) {
    state.uploadExtraction = null;
    dropzone?.classList.remove("hidden");
    document.getElementById("upload-hint")?.classList.add("hidden");
    statusArea.innerHTML = `<div class="alert alert-error" style="margin-top:0.5rem;">Could not read PDF: ${escapeHtml(err.message)}</div>`;
  } finally {
    dropzone?.classList.remove("is-disabled");
    if (fileInput) fileInput.value = "";
    updateResumeCharCounter();
  }
}

async function handleFetchDrive() {
  if (state.isRunning) return;
  const url = (document.getElementById("drive-url-input").value || "").trim();
  const statusArea = document.getElementById("drive-status-area");
  if (!url) {
    statusArea.innerHTML = `<div class="alert alert-error" style="margin-top:0.5rem;">Please paste a public Google Drive or Google Docs link first.</div>`;
    return;
  }

  const btn = document.getElementById("fetch-drive-btn");
  btn.disabled = true;
  btn.textContent = "Fetching...";
  document.getElementById("drive-hint")?.classList.add("hidden");
  statusArea.innerHTML = renderFetchProgressHtml("Downloading & parsing resume from Drive...");

  try {
    const res = await fetch("/api/fetch-drive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await readJsonSafe(res);
    if (!res.ok) throw new Error(data.detail || "Could not extract resume PDF.");

    state.driveExtraction = data;
    renderPdfReadyBanner("drive-status-area", "drive-hint", data, "drive");
    maybeAutoFillGithub(data.detected_github_username);
  } catch (err) {
    state.driveExtraction = null;
    document.getElementById("drive-hint").classList.add("hidden");
    statusArea.innerHTML = `<div class="alert alert-error" style="margin-top:0.5rem;">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Fetch PDF";
    updateResumeCharCounter();
  }
}

async function handleFetchJd() {
  if (state.isRunning) return;
  const url = (document.getElementById("jd-url-input").value || "").trim();
  const statusEl = document.getElementById("jd-fetch-status");
  if (!url) {
    statusEl.innerHTML = `<div class="alert alert-error">Please paste a job posting URL first.</div>`;
    return;
  }

  const btn = document.getElementById("fetch-jd-btn");
  btn.disabled = true;
  btn.textContent = "Fetching...";
  statusEl.innerHTML = renderFetchProgressHtml("Fetching & extracting job description...");

  try {
    const res = await fetch("/api/fetch-jd", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await readJsonSafe(res);
    if (!res.ok) throw new Error(data.detail || "Could not extract job text.");

    document.getElementById("jd-input").value = data.text || "";
    const methodLabel =
      data.extraction_method === "jsonld"
        ? "structured JobPosting JSON-LD"
        : data.extraction_method === "nextdata"
          ? "Next.js job metadata"
          : data.extraction_method === "api"
            ? "structured ATS job API"
            : "cleaned webpage text";
    statusEl.innerHTML = `<div class="muted-caption">Fetched via ${methodLabel} (${(data.text || "").length.toLocaleString()} chars) — review or edit below.</div>`;
  } catch (err) {
    statusEl.innerHTML = `<div class="alert alert-error">${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Fetch JD";
  }
}

function renderStepper(stage) {
  const completed = new Set(stage.completed || []);
  const skipped = new Set(stage.skipped || []);
  const active = new Set(stage.active || []);
  const failed = new Set(stage.failed || []);
  const notes = stage.node_notes || {};
  const durations = stage.node_durations || {};
  const retryCount = Number(stage.retry_count || 0);
  const pct = Number(stage.progress_pct || 0);
  const elapsed = Number(stage.elapsed || 0);

  let statusLabel = "Executing LangGraph nodes";
  if (failed.size > 0) statusLabel = "Pipeline stopped on error";
  else if (completed.size + skipped.size >= PIPELINE_STAGES.length && active.size === 0) {
    statusLabel = "Pipeline complete";
  }

  const cardsHtml = PIPELINE_STAGES.map(([key, title], idx) => {
    let cls = "is-pending";
    let icon = `<span class="step-num">${idx + 1}</span>`;
    let sub = "Queued";

    if (failed.has(key)) {
      cls = "is-failed";
      icon = `<span class="step-fail">✗</span>`;
      sub = "Failed";
    } else if (active.has(key)) {
      cls = "is-active";
      icon = `<span class="step-dot"></span>`;
      sub = key === "rewrite_coach" && retryCount >= 1 ? "Retry #2..." : "Running...";
    } else if (completed.has(key)) {
      cls = "is-done";
      icon = `<span class="step-check">✓</span>`;
      const dur = durations[key];
      sub = dur !== undefined ? `${notes[key] || "Done"} · ${Number(dur).toFixed(1)}s` : (notes[key] || "Done");
    } else if (skipped.has(key)) {
      cls = "is-skipped";
      icon = `<span class="step-skip">—</span>`;
      sub = "Skipped";
    }

    const retryBadge = key === "rewrite_coach" && retryCount > 1 ? `<span class="retry-pill">Retry</span>` : "";
    return `
      <div class="step-card ${cls}">
        <div class="step-head">${icon}<span class="step-title">${escapeHtml(title)}</span>${retryBadge}</div>
        <div class="step-sub">${escapeHtml(sub)}</div>
      </div>
    `;
  }).join("");

  document.getElementById("stepper-slot").innerHTML = `
    <div class="stepper-wrap">
      <div class="stepper-top">
        <div class="stepper-status">${escapeHtml(statusLabel)}</div>
        <div class="stepper-meta">${pct}% · ${elapsed.toFixed(1)}s</div>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%;"></div></div>
      <div class="steps-grid">${cardsHtml}</div>
    </div>
  `;
}

function renderScoreRingHtml(scorePct) {
  const clamped = Math.max(0, Math.min(100, Number(scorePct || 0)));
  let color = "#DC2626";
  let band = "Major Gaps";
  if (clamped >= 75) {
    color = "#059669";
    band = "Strong Fit";
  } else if (clamped >= 50) {
    color = "#D97706";
    band = "Moderate Fit";
  }
  const circ = 2 * Math.PI * 50;
  const offset = circ * (1 - clamped / 100);
  return `
    <div class="ring-card">
      <svg class="ring-svg" viewBox="0 0 120 120">
        <circle class="ring-bg" cx="60" cy="60" r="50"></circle>
        <circle class="ring-fg" cx="60" cy="60" r="50" stroke="${color}"
          stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"></circle>
      </svg>
      <div>
        <div class="ring-title">JD Match Score</div>
        <div class="ring-val">${clamped.toFixed(1)}%</div>
        <div class="ring-sub" style="color:${color};">${band}</div>
      </div>
    </div>
  `;
}

function renderScorecardTab() {
  const panel = document.getElementById("tab-scorecard");
  const match = state.reviewResult?.match_report;
  if (!match) {
    panel.innerHTML = `<div class="alert alert-warning">No match evaluation available.</div>`;
    return;
  }

  const barsHtml = (state.categoryBreakdown || [])
    .map((item) => {
      const pct = Number(item.score_pct || 0);
      const color = pct >= 75 ? "#059669" : pct >= 50 ? "#D97706" : "#DC2626";
      return `
        <div class="cat-row">
          <div class="cat-top">
            <span class="cat-name">${escapeHtml(item.label)} (${item.weight_pct}% weight · ${item.count} req)</span>
            <span class="cat-val" style="color:${color};">${pct.toFixed(0)}%</span>
          </div>
          <div class="cat-track"><div class="cat-fill" style="width:${pct.toFixed(1)}%;background:${color};"></div></div>
        </div>
      `;
    })
    .join("");

  const filter = state.scorecardFilter.toLowerCase();
  const criteria = (match.criteria || []).filter((c) => filter === "all" || c.status === filter);
  const evidenceHtml = criteria.length
    ? criteria
        .map((c) => {
          const pillCls = c.status === "met" ? "pill-met" : c.status === "partial" ? "pill-partial" : "pill-missing";
          return `
            <div class="evidence-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.35rem;">
                <strong>${escapeHtml(c.requirement)}</strong>
                <span class="status-pill ${pillCls}">${escapeHtml(c.status.toUpperCase())}</span>
              </div>
              <div style="font-size:0.78rem;color:#64748B;margin-bottom:0.25rem;">Category: <code>${escapeHtml(c.category)}</code></div>
              <div style="font-size:0.85rem;color:#334155;">Evidence: ${escapeHtml(c.evidence)}</div>
            </div>
          `;
        })
        .join("")
    : `<div class="muted-caption">No requirements match the '${escapeHtml(state.scorecardFilter)}' filter.</div>`;

  const filterButtons = ["All", "Met", "Partial", "Missing"]
    .map(
      (opt) =>
        `<button type="button" class="seg-btn ${state.scorecardFilter === opt ? "active" : ""}" data-score-filter="${opt}">${opt}</button>`
    )
    .join("");

  panel.innerHTML = `
    <p style="margin-top:0;">${escapeHtml(match.summary)}</p>
    ${barsHtml ? `<h4 style="margin-bottom:0.35rem;">Category Breakdown</h4><div class="cat-list">${barsHtml}</div>` : ""}
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
      <h4 style="margin:0;">Requirement Evidence</h4>
      <div class="segmented-bar">${filterButtons}</div>
    </div>
    <div class="scroll-panel">${evidenceHtml}</div>
  `;

  panel.querySelectorAll("[data-score-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scorecardFilter = btn.dataset.scoreFilter;
      renderScorecardTab();
    });
  });
}

function setQuestionPillLabel(btn, qNum) {
  const hasNote = Boolean((state.practiceNotes[qNum] || "").trim());
  btn.classList.toggle("has-note", hasNote);
  btn.innerHTML = hasNote
    ? `Q${qNum} <span class="q-done-dot" aria-label="answered">✓</span>`
    : `Q${qNum}`;
}

function renderManagerTab() {
  const panel = document.getElementById("tab-manager");
  const critique = state.reviewResult?.critique;
  if (!critique) {
    panel.innerHTML = `<div class="alert alert-warning">Hiring manager critique was not completed.</div>`;
    return;
  }

  const renderBullets = (title, items) => {
    const body = (items || []).length
      ? `<ul style="margin:0 0 0 1.1rem;padding:0;font-size:0.86rem;">${items.map((x) => `<li style="margin-bottom:0.35rem;">${escapeHtml(x)}</li>`).join("")}</ul>`
      : `<div class="muted-caption">None flagged.</div>`;
    return `<div class="sub-box"><h4>${title}</h4>${body}</div>`;
  };

  const questions = critique.interview_questions || [];
  let qSection = `<div class="muted-caption">No interview questions generated.</div>`;
  if (questions.length > 0) {
    if (state.selectedQ > questions.length) state.selectedQ = 1;
    const pills = questions
      .map((_, i) => {
        const qNum = i + 1;
        const hasNote = Boolean((state.practiceNotes[qNum] || "").trim());
        const activeCls = state.selectedQ === qNum ? "active" : "";
        const noteCls = hasNote ? "has-note" : "";
        const mark = hasNote ? ` <span class="q-done-dot" aria-label="answered">✓</span>` : "";
        return `<button type="button" class="seg-btn ${activeCls} ${noteCls}" data-q-idx="${qNum}">Q${qNum}${mark}</button>`;
      })
      .join("");
    const qText = questions[state.selectedQ - 1];
    const currentNote = state.practiceNotes[state.selectedQ] || "";
    qSection = `
      <div class="segmented-bar" style="margin-bottom:0.7rem;">${pills}</div>
      <div class="alert" style="background:#EEF2FF;border-color:#C7D2FE;color:#1E1B4B;">
        <strong>Q${state.selectedQ}:</strong> ${escapeHtml(qText)}
      </div>
      <label class="field-label" for="practice-note-input">Draft your practice answer for Q${state.selectedQ}</label>
      <textarea id="practice-note-input" class="text-area" style="height:105px;" placeholder="Outline your Situation, Task, Action, Result (STAR) metrics...">${escapeHtml(currentNote)}</textarea>
    `;
  }

  panel.innerHTML = `
    <div class="three-col">
      ${renderBullets("Vague Bullets", critique.vague_bullets)}
      ${renderBullets("Missing Metrics", critique.missing_metrics)}
      ${renderBullets("Red Flags", critique.red_flags)}
    </div>
    <h4 style="margin:0 0 0.5rem 0;">Tailored Technical Interview Prep</h4>
    ${qSection}
  `;

  panel.querySelectorAll("[data-q-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedQ = Number(btn.dataset.qIdx);
      renderManagerTab();
    });
  });

  const noteInput = document.getElementById("practice-note-input");
  if (noteInput) {
    noteInput.addEventListener("input", () => {
      state.practiceNotes[state.selectedQ] = noteInput.value;
      const activePill = panel.querySelector(`[data-q-idx="${state.selectedQ}"]`);
      if (activePill) setQuestionPillLabel(activePill, state.selectedQ);
    });
  }
}

function getCustomizedBullets() {
  const rewrites = state.reviewResult?.rewrites || [];
  return rewrites.map((item, idx) => {
    const phs = extractPlaceholders(item.rewritten_xyz);
    const vals = state.placeholderValues[idx] || {};
    const customized = applyPlaceholders(item.rewritten_xyz, vals);
    const remaining = extractPlaceholders(customized);
    return {
      original: item.original_bullet,
      customized,
      ready: remaining.length === 0,
      remaining,
      placeholders: phs,
      missing_info_prompt: item.missing_info_prompt,
    };
  });
}

function renderRewriterTab() {
  const panel = document.getElementById("tab-rewriter");
  const rewrites = state.reviewResult?.rewrites || [];
  if (!rewrites.length) {
    panel.innerHTML = `<div class="alert alert-warning">No rewritten bullets available.</div>`;
    return;
  }

  const guardOk = state.reviewResult?.guardrail_passed !== false;
  const attempts = Number(state.reviewResult?.rewrite_attempts || 1);
  const banner = guardOk
    ? `<div class="alert alert-success">Anti-Hallucination Guardrail PASSED (${attempts} attempt(s)) — zero fabricated numbers.</div>`
    : `<div class="alert alert-warning">Guardrail warning after ${attempts} attempts — verify all numeric claims carefully.</div>`;

  const cardsHtml = rewrites
    .map((item, idx) => {
      const phs = extractPlaceholders(item.rewritten_xyz);
      const vals = state.placeholderValues[idx] || {};
      const customized = applyPlaceholders(item.rewritten_xyz, vals);
      const remaining = extractPlaceholders(customized);
      const statusHtml = remaining.length
        ? `<div class="alert alert-warning" style="margin-top:0.5rem;">Remaining placeholders: <code>${escapeHtml(remaining.join(", "))}</code></div>`
        : `<div class="alert alert-success" style="margin-top:0.5rem;">All placeholders filled — bullet ready for your resume!</div>`;

      const phInputs = phs.length
        ? `<div class="two-col" style="margin-top:0.55rem;">${phs
            .map(
              (ph) => `
              <div>
                <label class="field-label">Replace ${escapeHtml(ph)}</label>
                <input type="text" class="text-input ph-input" data-rw-idx="${idx}" data-ph="${escapeHtml(ph)}" value="${escapeHtml(vals[ph] || "")}" placeholder="Real metric for ${escapeHtml(ph)}" />
              </div>`
            )
            .join("")}</div>`
        : "";

      return `
        <div class="rewrite-card">
          <div class="bullet-card-head">
            <span style="font-weight:700;">Bullet ${idx + 1}</span>
            <button type="button" class="btn btn-secondary btn-compact copy-bullet-btn" data-rw-idx="${idx}" title="Copy customized bullet">📋 Copy Bullet</button>
          </div>
          <div class="two-col">
            <div>
              <div class="field-label">Original</div>
              <div style="font-size:0.86rem;color:#334155;">${escapeHtml(item.original_bullet)}</div>
            </div>
            <div>
              <div class="field-label">XYZ Rewrite (Live Preview)</div>
              <div class="alert alert-success" id="rw-preview-${idx}" style="margin:0;font-size:0.86rem;">${escapeHtml(customized)}</div>
            </div>
          </div>
          <div class="muted-caption" style="margin-top:0.45rem;"><strong>Metric Needed:</strong> ${escapeHtml(item.missing_info_prompt)}</div>
          ${phInputs}
          <div id="rw-status-${idx}">${statusHtml}</div>
        </div>
      `;
    })
    .join("");

  panel.innerHTML = `${banner}<div class="scroll-panel">${cardsHtml}</div>`;

  panel.querySelectorAll(".copy-bullet-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.rwIdx);
      const customized = applyPlaceholders(rewrites[idx].rewritten_xyz, state.placeholderValues[idx] || {});
      const rem = extractPlaceholders(customized);
      const msg = rem.length
        ? "Copied draft bullet (still contains [placeholders])."
        : "Bullet copied to clipboard!";
      copyTextToClipboard(customized, msg);
    });
  });

  panel.querySelectorAll(".ph-input").forEach((inp) => {
    inp.addEventListener("input", () => {
      const idx = Number(inp.dataset.rwIdx);
      const ph = inp.dataset.ph;
      if (!state.placeholderValues[idx]) state.placeholderValues[idx] = {};
      state.placeholderValues[idx][ph] = inp.value;

      const customized = applyPlaceholders(rewrites[idx].rewritten_xyz, state.placeholderValues[idx]);
      document.getElementById(`rw-preview-${idx}`).textContent = customized;
      const rem = extractPlaceholders(customized);
      document.getElementById(`rw-status-${idx}`).innerHTML = rem.length
        ? `<div class="alert alert-warning" style="margin-top:0.5rem;">Remaining placeholders: <code>${escapeHtml(rem.join(", "))}</code></div>`
        : `<div class="alert alert-success" style="margin-top:0.5rem;">All placeholders filled — bullet ready for your resume!</div>`;
    });
  });
}

function buildGithubUrl(username, repoEntry = "") {
  const cleanUser = String(username || "").trim().replace(/^@/, "");
  const segRe = /^[A-Za-z0-9._-]+$/;
  if (!repoEntry) {
    return /^[A-Za-z0-9-]+$/.test(cleanUser)
      ? `https://github.com/${encodeURIComponent(cleanUser)}`
      : null;
  }
  const raw = String(repoEntry).trim().replace(/^\/+|\/+$/g, "");
  if (!raw) return null;
  const parts = raw.includes("/") ? raw.split("/") : [cleanUser, raw];
  if (parts.length < 2 || !parts[0] || !parts[1]) return null;
  if (!segRe.test(parts[0]) || !segRe.test(parts[1])) return null;
  return `https://github.com/${encodeURIComponent(parts[0])}/${encodeURIComponent(parts[1])}`;
}

function renderGithubTab() {
  const panel = document.getElementById("tab-github");
  const gh = state.reviewResult?.github_report;
  if (!gh) {
    panel.innerHTML = `<div class="alert" style="background:#EEF2FF;border-color:#C7D2FE;color:#3730A3;">No GitHub username was provided or detected on the resume.</div>`;
    return;
  }

  const profileUrl = buildGithubUrl(gh.username);
  const profileHtml = profileUrl
    ? `<a class="gh-profile-link" href="${profileUrl}" target="_blank" rel="noopener noreferrer"><code>${escapeHtml(gh.username)}</code> ↗</a>`
    : `<code>${escapeHtml(gh.username)}</code>`;

  const reposHtml = (gh.analyzed_repos || []).length
    ? (gh.analyzed_repos || [])
        .map((r) => {
          const url = buildGithubUrl(gh.username, r);
          return url
            ? `<a class="repo-chip" href="${url}" target="_blank" rel="noopener noreferrer">${escapeHtml(r)} ↗</a>`
            : `<span class="repo-chip">${escapeHtml(r)}</span>`;
        })
        .join("")
    : `<span class="muted-caption">None</span>`;

  const renderList = (title, items, emptyMsg) => {
    const body = (items || []).length
      ? `<ul style="margin:0 0 0 1.1rem;padding:0;font-size:0.86rem;">${items.map((x) => `<li style="margin-bottom:0.35rem;">${escapeHtml(x)}</li>`).join("")}</ul>`
      : `<div class="muted-caption">${escapeHtml(emptyMsg)}</div>`;
    return `<div class="sub-box"><h4>${title}</h4>${body}</div>`;
  };

  panel.innerHTML = `
    <div style="margin-bottom:0.8rem;">
      <strong>Username:</strong> ${profileHtml}
      <div style="margin-top:0.4rem;">${reposHtml}</div>
    </div>
    <div class="three-col">
      ${renderList("Verified Skills", gh.verified_skills, "None verified in public repos.")}
      ${renderList("Undersold Projects", gh.undersold_projects, "None detected.")}
      ${renderList("Inconsistencies / Notes", gh.inconsistencies, "No inconsistencies flagged.")}
    </div>
  `;
}

function downloadBlob(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function buildCustomizedNotesMarkdown() {
  const lines = ["# HireLens AI — Customized Bullets & Interview Prep", "", "## Customized XYZ Resume Bullets", ""];
  const bullets = getCustomizedBullets();
  if (bullets.length) {
    bullets.forEach((b, i) => {
      lines.push(`### Bullet ${i + 1} (${b.ready ? "Ready" : "Draft"})`);
      lines.push(`- **Original:** ${b.original}`);
      lines.push(`- **Customized XYZ:** ${b.customized}`);
      lines.push("");
    });
  } else {
    lines.push("_No rewritten bullets available._", "");
  }

  lines.push("## Tailored Technical Interview Prep Notes", "");
  const questions = state.reviewResult?.critique?.interview_questions || [];
  if (questions.length) {
    questions.forEach((q, i) => {
      const note = (state.practiceNotes[i + 1] || "").trim() || "_No practice answer drafted yet._";
      lines.push(`### Q${i + 1}: ${q}`, note, "");
    });
  } else {
    lines.push("_No interview questions available._", "");
  }
  return lines.join("\n").trim() + "\n";
}

function formatInlineMarkdown(rawText) {
  let escaped = escapeHtml(rawText);
  const tokens = [];
  const stash = (html) => {
    const idx = tokens.length;
    tokens.push(html);
    return `\u0000TOK${idx}\u0000`;
  };

  escaped = escaped.replace(/`([^`\n]+?)`/g, (_m, code) => stash(`<code>${code}</code>`));
  escaped = escaped.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_m, label, url) => stash(`<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`)
  );

  escaped = escaped.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
  escaped = escaped.replace(/(^|[\s(>])_([^_\n]+?)_(?=[\s).,!?:;<]|$)/g, "$1<em>$2</em>");
  escaped = escaped.replace(/(^|[\s(>])\*([^*\n]+?)\*(?=[\s).,!?:;<]|$)/g, "$1<em>$2</em>");

  return escaped.replace(/\u0000TOK(\d+)\u0000/g, (_m, idx) => tokens[Number(idx)] || "");
}

function splitMarkdownTableRow(line) {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.trim());
}

function renderSafeMarkdown(markdown) {
  const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    if (trimmed.startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      out.push(`<pre class="md-pre"><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
      continue;
    }

    if (/^---+$/.test(trimmed) || /^\*\*\*+$/.test(trimmed)) {
      out.push(`<hr class="md-hr" />`);
      i += 1;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      const lvl = Math.min(4, headingMatch[1].length);
      out.push(`<h${lvl} class="md-h${lvl}">${formatInlineMarkdown(headingMatch[2])}</h${lvl}>`);
      i += 1;
      continue;
    }

    if (/^>\s?/.test(trimmed)) {
      const quoteLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(formatInlineMarkdown(lines[i].trim().replace(/^>\s?/, "")));
        i += 1;
      }
      out.push(`<blockquote class="md-quote">${quoteLines.join("<br />")}</blockquote>`);
      continue;
    }

    if (
      trimmed.startsWith("|") &&
      i + 1 < lines.length &&
      /^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*(:?-{2,}:?\s*)?\|?\s*$/.test(lines[i + 1])
    ) {
      const headers = splitMarkdownTableRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|") && !lines[i].trim().startsWith("```")) {
        bodyRows.push(splitMarkdownTableRow(lines[i]));
        i += 1;
      }
      const headHtml = `<thead><tr>${headers.map((h) => `<th>${formatInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
      const bodyHtml = bodyRows.length
        ? `<tbody>${bodyRows
            .map((row) => {
              const cells = headers.map((_h, idx) => `<td>${formatInlineMarkdown(row[idx] ?? "")}</td>`).join("");
              return `<tr>${cells}</tr>`;
            })
            .join("")}</tbody>`
        : "";
      out.push(`<div class="md-table-wrap"><table class="md-table">${headHtml}${bodyHtml}</table></div>`);
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const m = lines[i].match(/^(\s*)[-*]\s+(.*)$/);
        const nestedCls = m[1].length >= 2 ? ' class="md-li-nested"' : "";
        items.push(`<li${nestedCls}>${formatInlineMarkdown(m[2])}</li>`);
        i += 1;
      }
      out.push(`<ul class="md-list">${items.join("")}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const m = lines[i].match(/^\s*\d+\.\s+(.*)$/);
        items.push(`<li>${formatInlineMarkdown(m[1])}</li>`);
        i += 1;
      }
      out.push(`<ol class="md-list">${items.join("")}</ol>`);
      continue;
    }

    const paraLines = [];
    while (i < lines.length) {
      const cur = lines[i];
      const curTrim = cur.trim();
      if (
        !curTrim ||
        curTrim.startsWith("```") ||
        /^---+$/.test(curTrim) ||
        /^(#{1,4})\s+/.test(curTrim) ||
        /^>\s?/.test(curTrim) ||
        /^\s*[-*]\s+/.test(cur) ||
        /^\s*\d+\.\s+/.test(cur) ||
        (curTrim.startsWith("|") &&
          i + 1 < lines.length &&
          /^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*(:?-{2,}:?\s*)?\|?\s*$/.test(lines[i + 1]))
      ) {
        break;
      }
      paraLines.push(formatInlineMarkdown(curTrim));
      i += 1;
    }
    if (paraLines.length) {
      out.push(`<p class="md-p">${paraLines.join("<br />")}</p>`);
    }
  }

  return out.join("");
}

function getExportDeliverables() {
  const finalMd = state.reviewResult?.final_markdown || "_Report markdown unavailable._";
  const notesMd = buildCustomizedNotesMarkdown();
  const jsonStr = JSON.stringify(state.reviewResult || {}, null, 2);
  return {
    report: { title: "HireLens AI — Full Candidate Evaluation Report", content: finalMd, kind: "markdown", filename: "hirelens_review.md", mime: "text/markdown" },
    notes: { title: "HireLens AI — My Bullets & Interview Prep", content: notesMd, kind: "markdown", filename: "hirelens_customized_notes.md", mime: "text/markdown" },
    json: { title: "HireLens AI — Structured Review Data (.json)", content: jsonStr, kind: "json", filename: "hirelens_review.json", mime: "application/json" },
  };
}

function buildActiveDocHtml(doc) {
  if (doc.kind === "json") {
    return `<pre class="json-viewer">${escapeHtml(doc.content)}</pre>`;
  }
  if (state.exportMode === "raw") {
    return `<pre class="raw-viewer">${escapeHtml(doc.content)}</pre>`;
  }
  return `<article class="doc-viewer">${renderSafeMarkdown(doc.content)}</article>`;
}

function renderDocSwitcherHtml(activeKey) {
  return `
    <div class="segmented-bar" role="tablist" aria-label="Deliverable preview selector">
      <button type="button" class="seg-btn ${activeKey === "report" ? "active" : ""}" data-export-doc="report">📄 Full Report</button>
      <button type="button" class="seg-btn ${activeKey === "notes" ? "active" : ""}" data-export-doc="notes">📝 My Bullets &amp; Prep</button>
      <button type="button" class="seg-btn ${activeKey === "json" ? "active" : ""}" data-export-doc="json">🧾 Structured JSON</button>
    </div>
  `;
}

function bindDocSwitcherButtons(container, onChange) {
  container.querySelectorAll("[data-export-doc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.exportDoc = btn.dataset.exportDoc;
      onChange();
    });
  });
}

function renderModeToggleHtml(isJson) {
  if (isJson) return "";
  return `
    <div class="segmented-bar" role="group" aria-label="View mode">
      <button type="button" class="seg-btn ${state.exportMode === "formatted" ? "active" : ""}" data-export-mode="formatted">Formatted</button>
      <button type="button" class="seg-btn ${state.exportMode === "raw" ? "active" : ""}" data-export-mode="raw">Raw</button>
    </div>
  `;
}

function bindModeToggleButtons(container, onChange) {
  container.querySelectorAll("[data-export-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.exportMode = btn.dataset.exportMode;
      onChange();
    });
  });
}

async function copyTextToClipboard(text, successMsg = "Copied to clipboard!") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(successMsg);
  } catch {
    showToast("Clipboard copy blocked — please copy manually.");
  }
}

async function copyActiveDoc() {
  const docs = getExportDeliverables();
  const activeDoc = docs[state.exportDoc] || docs.report;
  await copyTextToClipboard(activeDoc.content);
}

function renderDocModal() {
  const docs = getExportDeliverables();
  const activeKey = docs[state.exportDoc] ? state.exportDoc : "report";
  const doc = docs[activeKey];
  document.getElementById("doc-modal-title").textContent = doc.title;

  const docSlot = document.getElementById("doc-modal-doc-slot");
  docSlot.innerHTML = renderDocSwitcherHtml(activeKey);
  bindDocSwitcherButtons(docSlot, () => {
    renderDocModal();
    renderExportTab();
  });

  const modeSlot = document.getElementById("doc-modal-mode-slot");
  modeSlot.innerHTML = renderModeToggleHtml(doc.kind === "json");
  bindModeToggleButtons(modeSlot, () => {
    renderDocModal();
    renderExportTab();
  });

  document.getElementById("doc-modal-body").innerHTML = buildActiveDocHtml(doc);
}

function openDocModal() {
  lastFocusedBeforeModal = document.activeElement;
  renderDocModal();
  document.getElementById("doc-modal-backdrop").classList.add("is-open");
  document.body.style.overflow = "hidden";
  document.getElementById("close-doc-modal-btn")?.focus();
}

function closeDocModal() {
  const backdrop = document.getElementById("doc-modal-backdrop");
  if (backdrop.classList.contains("is-open")) {
    backdrop.classList.remove("is-open");
    document.body.style.overflow = "";
    if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === "function") {
      lastFocusedBeforeModal.focus();
    }
    lastFocusedBeforeModal = null;
  }
}

function printActiveDoc() {
  const docs = getExportDeliverables();
  const doc = docs[state.exportDoc] || docs.report;
  const printRoot = document.getElementById("print-root");
  const bodyHtml =
    doc.kind === "json"
      ? `<pre class="json-viewer">${escapeHtml(doc.content)}</pre>`
      : `<article class="doc-viewer doc-viewer-print">${renderSafeMarkdown(doc.content)}</article>`;
  printRoot.innerHTML = bodyHtml;
  window.print();
}

function renderExportTab() {
  const panel = document.getElementById("tab-export");
  const docs = getExportDeliverables();
  const activeKey = docs[state.exportDoc] ? state.exportDoc : "report";
  const activeDoc = docs[activeKey];
  const isJson = activeDoc.kind === "json";

  panel.innerHTML = `
    <div class="export-downloads-row">
      <button type="button" class="btn btn-secondary" id="dl-md-btn">⬇️ Report (.md)</button>
      <button type="button" class="btn btn-secondary" id="dl-json-btn">⬇️ Structured Data (.json)</button>
      <button type="button" class="btn btn-secondary" id="dl-notes-btn">⬇️ My Bullets &amp; Prep (.md)</button>
    </div>

    <div class="viewer-toolbar">
      ${renderDocSwitcherHtml(activeKey)}

      <div class="viewer-actions">
        ${renderModeToggleHtml(isJson)}
        <button type="button" class="btn btn-secondary btn-compact" id="copy-doc-btn" title="Copy current document">📋 Copy</button>
        <button type="button" class="btn btn-secondary btn-compact" id="expand-doc-btn" title="Read in full screen">⛶ Expand</button>
        <button type="button" class="btn btn-secondary btn-compact" id="print-doc-btn" title="Print or Save as PDF">🖨️ Print / PDF</button>
      </div>
    </div>

    <div class="doc-viewer-shell" id="export-viewer-shell">
      ${buildActiveDocHtml(activeDoc)}
    </div>
  `;

  document.getElementById("dl-md-btn").addEventListener("click", () => {
    downloadBlob(docs.report.filename, docs.report.content, docs.report.mime);
  });
  document.getElementById("dl-json-btn").addEventListener("click", () => {
    downloadBlob(docs.json.filename, docs.json.content, docs.json.mime);
  });
  document.getElementById("dl-notes-btn").addEventListener("click", () => {
    downloadBlob(docs.notes.filename, docs.notes.content, docs.notes.mime);
  });

  bindDocSwitcherButtons(panel, renderExportTab);

  bindModeToggleButtons(panel, renderExportTab);

  document.getElementById("copy-doc-btn").addEventListener("click", copyActiveDoc);

  document.getElementById("expand-doc-btn").addEventListener("click", openDocModal);
  document.getElementById("print-doc-btn").addEventListener("click", printActiveDoc);
}

function setInputsCollapsed(collapsed) {
  state.inputsCollapsed = Boolean(collapsed);
  const wrap = document.getElementById("input-collapse-wrap");
  if (wrap) {
    wrap.classList.toggle("is-collapsed", state.inputsCollapsed);
    wrap.setAttribute("aria-hidden", String(state.inputsCollapsed));
    if ("inert" in wrap) wrap.inert = state.inputsCollapsed;
  }
  const toggleBtn = document.getElementById("toggle-inputs-btn");
  if (toggleBtn) {
    toggleBtn.classList.toggle("is-collapsed", state.inputsCollapsed);
    toggleBtn.setAttribute("aria-expanded", String(!state.inputsCollapsed));
    const labelEl = toggleBtn.querySelector(".toggle-inputs-label");
    if (labelEl) {
      labelEl.textContent = state.inputsCollapsed ? "Edit Inputs" : "Hide Inputs";
    } else {
      toggleBtn.textContent = state.inputsCollapsed ? "▼ Edit Inputs" : "▲ Hide Inputs";
    }
  }
}

function renderDashboard() {
  const dash = document.getElementById("results-dashboard");
  const guide = document.getElementById("empty-guide");
  const pill = document.getElementById("hero-status-pill");
  const resetBtn = document.getElementById("new-review-btn");
  const toggleInputsBtn = document.getElementById("toggle-inputs-btn");

  if (!state.reviewResult) {
    dash.classList.add("hidden");
    if (!state.isRunning) guide.classList.remove("hidden");
    pill.textContent = "Ready for Review";
    pill.classList.remove("ready");
    resetBtn.classList.add("hidden");
    toggleInputsBtn?.classList.add("hidden");
    setInputsCollapsed(false);
    return;
  }

  guide.classList.add("hidden");
  dash.classList.remove("hidden");
  pill.textContent = "Review Ready";
  pill.classList.add("ready");
  resetBtn.classList.remove("hidden");
  toggleInputsBtn?.classList.remove("hidden");

  const warnSlot = document.getElementById("partial-warning-slot");
  warnSlot.innerHTML = state.partialNotice
    ? `<div class="alert alert-warning">${escapeHtml(state.partialNotice)}</div>`
    : "";

  const match = state.reviewResult.match_report;
  const ringHtml = match
    ? renderScoreRingHtml(match.weighted_score_pct)
    : `<div class="kpi-card"><div class="kpi-label">JD Match Score</div><div class="kpi-val">N/A</div></div>`;

  let metVal = "N/A";
  let metSub = "No criteria";
  if (match && match.criteria) {
    const met = match.criteria.filter((c) => c.status === "met").length;
    const partial = match.criteria.filter((c) => c.status === "partial").length;
    const total = match.criteria.length;
    metVal = `${met} / ${total}`;
    metSub = `${partial} partial · ${total - met - partial} missing`;
  }

  const guardOk = state.reviewResult.guardrail_passed !== false;
  const guardColor = guardOk ? "#059669" : "#D97706";
  const guardTxt = guardOk ? "Verified Clean" : "Check Warnings";
  const attempts = Number(state.reviewResult.rewrite_attempts || 0);
  const maxRetries = Number(state.health?.max_rewrite_retries || 2);

  document.getElementById("kpi-grid").innerHTML = `
    ${ringHtml}
    <div class="kpi-card">
      <div class="kpi-label">Requirements Met</div>
      <div class="kpi-val">${escapeHtml(metVal)}</div>
      <div class="kpi-sub">${escapeHtml(metSub)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Truthfulness Guardrail</div>
      <div class="kpi-val" style="color:${guardColor};font-size:1.3rem;">${guardTxt}</div>
      <div class="kpi-sub">${attempts}/${maxRetries} rewrite attempt(s)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Pipeline Runtime</div>
      <div class="kpi-val">${Number(state.elapsed || 0).toFixed(1)}s</div>
      <div class="kpi-sub">Provider: ${escapeHtml(state.provider)}</div>
    </div>
  `;

  renderScorecardTab();
  renderManagerTab();
  renderRewriterTab();
  renderGithubTab();
  renderExportTab();
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  ["scorecard", "manager", "rewriter", "github", "export"].forEach((name) => {
    document.getElementById(`tab-${name}`).classList.toggle("hidden", name !== tabName);
  });
  if (tabName === "export" && state.reviewResult) {
    renderExportTab();
  }
}

function switchInputMode(mode) {
  state.inputMode = mode;
  document.querySelectorAll("[data-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  document.getElementById("panel-upload-pdf").classList.toggle("hidden", mode !== "Upload PDF");
  document.getElementById("panel-drive-link").classList.toggle("hidden", mode !== "Drive Link");
  document.getElementById("panel-paste-text").classList.toggle("hidden", mode !== "Paste Text");
  updateResumeCharCounter();
}

function resetReview() {
  if (state.isRunning) return;
  state.reviewResult = null;
  state.categoryBreakdown = [];
  state.elapsed = 0;
  state.partialNotice = null;
  state.scorecardFilter = "All";
  state.selectedQ = 1;
  state.practiceNotes = {};
  state.placeholderValues = {};
  state.exportDoc = "report";
  state.exportMode = "formatted";
  setInputsCollapsed(false);
  closeDocModal();
  document.getElementById("stepper-slot").innerHTML = "";
  document.getElementById("run-alert-area").innerHTML = "";
  renderDashboard();
  showToast("Results cleared — update inputs or run a new review.");
}

function handleLoadDemo() {
  if (state.isRunning) return;
  const data = FALLBACK_DEMO;

  switchInputMode("Paste Text");
  document.getElementById("resume-text-input").value = data.resume_text || "";
  document.getElementById("jd-input").value = data.job_description || "";
  document.getElementById("github-input").value = data.github_username || "";
  state.autoFilledGithub = data.github_username || "";
  document.getElementById("drive-url-input").value = "";
  document.getElementById("jd-url-input").value = "";
  document.getElementById("jd-fetch-status").innerHTML = "";
  renderPdfReadyBanner("drive-status-area", "drive-hint", null, "drive");
  renderPdfReadyBanner("upload-status-area", "upload-hint", null, "upload");
  document.getElementById("run-alert-area").innerHTML = "";
  const pdfInput = document.getElementById("pdf-file-input");
  if (pdfInput) pdfInput.value = "";
  state.driveExtraction = null;
  state.uploadExtraction = null;
  state.partialNotice = null;
  setInputsCollapsed(false);
  updateGithubInputLink();
  updateResumeCharCounter();

  if (window.innerWidth <= 960) {
    setSidebarOpen(false);
  }
  showToast("Sample resume & JD loaded!");
}

function setControlsRunning(running) {
  const runBtn = document.getElementById("run-review-btn");
  runBtn.disabled = running;
  runBtn.textContent = running ? "⏳ Running HireLens Review..." : "🚀 Run HireLens Review";
  ["new-review-btn", "load-demo-btn", "fetch-drive-btn", "fetch-jd-btn", "pdf-file-input"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = running;
  });
  document.getElementById("pdf-dropzone")?.classList.toggle("is-disabled", running);
}

async function runReviewStream() {
  const alertArea = document.getElementById("run-alert-area");
  alertArea.innerHTML = "";

  const resume = getActiveResumeInput();
  const jdText = (document.getElementById("jd-input").value || "").trim();
  const githubUser = (document.getElementById("github-input").value || "").trim();
  const visitorKey = (document.getElementById("visitor-key-input").value || "").trim();

  if (!resume.text.trim()) {
    alertArea.innerHTML = `<div class="alert alert-error">Please upload a PDF, fetch a Drive link, or paste resume text first.</div>`;
    return;
  }
  if (!jdText) {
    alertArea.innerHTML = `<div class="alert alert-error">Please paste or fetch a target Job Description.</div>`;
    return;
  }

  const provider = state.health?.provider || "gemini";
  const maxRuns = Number(state.health?.max_host_runs || 5);
  const usingHostKey = state.health?.host_key_configured && !(visitorKey && provider === "gemini");
  if (usingHostKey && state.hostRunsUsed >= maxRuns) {
    const msg =
      provider === "gemini"
        ? "Demo run limit reached for this browser session. Paste your own free Gemini API key in the sidebar to continue."
        : "Demo run limit reached for this browser session on the host Groq key.";
    alertArea.innerHTML = `<div class="alert alert-error">${msg}</div>`;
    return;
  }

  state.isRunning = true;
  setControlsRunning(true);
  document.getElementById("empty-guide").classList.add("hidden");
  const skeletonSlot = document.getElementById("skeleton-slot");
  skeletonSlot.innerHTML = `
    <div class="skel-grid"><div class="skel-card"></div><div class="skel-card"></div><div class="skel-card"></div></div>
  `;
  document.getElementById("stepper-slot").scrollIntoView({ behavior: "smooth", block: "nearest" });

  try {
    const response = await fetch("/api/review/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume_text: resume.text,
        extracted_links: resume.links,
        job_description: jdText,
        github_username: githubUser || null,
        visitor_api_key: visitorKey || null,
      }),
    });

    if (!response.ok || !response.body) {
      const errData = await readJsonSafe(response);
      throw new Error(errData.detail || `Server returned HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let receivedTerminalEvent = false;
    let lastStage = null;

    const processFrame = (frame) => {
      if (!frame.trim()) return;
      let eventName = "message";
      let dataLine = "";
      for (const line of frame.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (!dataLine) return;
      const payload = JSON.parse(dataLine);

      if (eventName === "stage") {
        lastStage = payload;
        renderStepper(payload);
        if (payload.trimmed) {
          alertArea.innerHTML = `<div class="alert alert-warning">Resume exceeded character budget and was trimmed to protect free-tier token limits.</div>`;
        }
      } else if (eventName === "complete") {
        receivedTerminalEvent = true;
        document.getElementById("skeleton-slot").innerHTML = "";
        if (usingHostKey) {
          state.hostRunsUsed = Math.min(maxRuns, state.hostRunsUsed + 1);
          renderQuotaAndStack();
        }
        state.reviewResult = payload.result;
        state.categoryBreakdown = payload.category_breakdown || [];
        state.elapsed = payload.elapsed || 0;
        state.provider = payload.provider || state.provider;
        state.partialNotice = null;
        state.practiceNotes = {};
        state.placeholderValues = {};
        state.selectedQ = 1;
        state.exportDoc = "report";
        state.exportMode = "formatted";
        renderDashboard();
        document.getElementById("results-dashboard")?.scrollIntoView({ behavior: "smooth", block: "start" });
        showToast(`HireLens AI review complete in ${Number(state.elapsed).toFixed(1)}s!`);
      } else if (eventName === "error") {
        receivedTerminalEvent = true;
        document.getElementById("skeleton-slot").innerHTML = "";
        if (payload.stage) {
          lastStage = payload.stage;
          renderStepper(payload.stage);
        }
        alertArea.innerHTML = `
          <div class="alert alert-error"><strong>${escapeHtml(payload.headline)}</strong> — ${escapeHtml(payload.hint)}</div>
          <details class="tech-details">
            <summary>Technical error details</summary>
            <pre>${escapeHtml(payload.detail || "")}</pre>
          </details>
        `;
        if (payload.partial_result) {
          state.reviewResult = payload.partial_result;
          state.categoryBreakdown = payload.category_breakdown || [];
          state.elapsed = payload.elapsed || 0;
          state.provider = payload.provider || state.provider;
          state.partialNotice =
            "Showing partial results completed before the pipeline stopped (some downstream tabs may be incomplete).";
          renderDashboard();
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";
      frames.forEach(processFrame);
    }

    if (buffer.trim()) {
      processFrame(buffer);
    }

    if (!receivedTerminalEvent) {
      document.getElementById("skeleton-slot").innerHTML = "";
      if (lastStage) {
        const failedList = lastStage.active?.length ? lastStage.active : ["parse_resume"];
        renderStepper({ ...lastStage, active: [], failed: failedList });
      }
      alertArea.innerHTML = `<div class="alert alert-error"><strong>Stream ended unexpectedly (possible 60s serverless timeout)</strong> — Please retry, paste your own fast Gemini API key in the sidebar, or try again in a few seconds.</div>`;
    }
  } catch (err) {
    document.getElementById("skeleton-slot").innerHTML = "";
    alertArea.innerHTML = `<div class="alert alert-error"><strong>Request failed</strong> — ${escapeHtml(err.message)}</div>`;
  } finally {
    state.isRunning = false;
    setControlsRunning(false);
    if (!state.reviewResult) {
      document.getElementById("empty-guide").classList.remove("hidden");
    }
  }
}

function setSidebarOpen(open) {
  const sidebar = document.getElementById("sidebar");
  const openBtn = document.getElementById("open-sidebar-btn");
  const backdrop = document.getElementById("sidebar-backdrop");
  sidebar.classList.toggle("collapsed", !open);
  openBtn.classList.toggle("hidden", open);
  if (backdrop) {
    backdrop.classList.toggle("is-open", open && window.innerWidth <= 960);
  }
}

function hasUnsavedWork() {
  if (state.isRunning) return true;
  const hasNotes = Object.values(state.practiceNotes || {}).some((v) => String(v || "").trim().length > 0);
  const hasPlaceholders = Object.values(state.placeholderValues || {}).some((map) =>
    Object.values(map || {}).some((v) => String(v || "").trim().length > 0)
  );
  return Boolean(state.reviewResult && (hasNotes || hasPlaceholders));
}

document.addEventListener("DOMContentLoaded", () => {
  const savedKey = sessionStorage.getItem("hirelens_visitor_key") || "";
  const keyInput = document.getElementById("visitor-key-input");
  if (keyInput) {
    keyInput.value = savedKey;
    keyInput.addEventListener("input", () => {
      sessionStorage.setItem("hirelens_visitor_key", keyInput.value);
      renderQuotaAndStack();
    });
  }

  document.getElementById("toggle-key-vis")?.addEventListener("click", () => {
    if (keyInput) keyInput.type = keyInput.type === "password" ? "text" : "password";
  });

  document.getElementById("close-sidebar-btn")?.addEventListener("click", () => setSidebarOpen(false));
  document.getElementById("open-sidebar-btn")?.addEventListener("click", () => setSidebarOpen(true));
  document.getElementById("sidebar-backdrop")?.addEventListener("click", () => setSidebarOpen(false));
  if (window.innerWidth <= 960) {
    setSidebarOpen(false);
  }

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => switchInputMode(btn.dataset.mode));
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  const fileInput = document.getElementById("pdf-file-input");
  const dropzone = document.getElementById("pdf-dropzone");
  fileInput?.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) handlePdfUpload(fileInput.files[0]);
  });
  dropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!state.isRunning) dropzone.classList.add("dragover");
  });
  dropzone?.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (!state.isRunning && e.dataTransfer?.files?.[0]) handlePdfUpload(e.dataTransfer.files[0]);
  });

  document.getElementById("resume-text-input")?.addEventListener("input", updateResumeCharCounter);
  document.getElementById("github-input")?.addEventListener("input", updateGithubInputLink);
  document.getElementById("drive-url-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleFetchDrive();
    }
  });
  document.getElementById("jd-url-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleFetchJd();
    }
  });

  document.getElementById("fetch-drive-btn")?.addEventListener("click", handleFetchDrive);
  document.getElementById("fetch-jd-btn")?.addEventListener("click", handleFetchJd);
  document.getElementById("load-demo-btn")?.addEventListener("click", handleLoadDemo);
  document.getElementById("run-review-btn")?.addEventListener("click", runReviewStream);
  document.getElementById("toggle-inputs-btn")?.addEventListener("click", () => {
    setInputsCollapsed(!state.inputsCollapsed);
  });
  document.getElementById("new-review-btn")?.addEventListener("click", resetReview);

  const modalBackdrop = document.getElementById("doc-modal-backdrop");
  document.getElementById("close-doc-modal-btn")?.addEventListener("click", closeDocModal);
  document.getElementById("modal-copy-btn")?.addEventListener("click", copyActiveDoc);
  document.getElementById("modal-print-btn")?.addEventListener("click", printActiveDoc);
  modalBackdrop?.addEventListener("click", (e) => {
    if (e.target === modalBackdrop) closeDocModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDocModal();
  });
  window.addEventListener("beforeunload", (e) => {
    if (hasUnsavedWork()) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  updateGithubInputLink();
  updateResumeCharCounter();
  loadHealth();
});
