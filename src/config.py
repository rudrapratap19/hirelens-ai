"""Central configuration and LLM provider factory.

Keeping model instantiation in one place lets every LangGraph node ask for a
'fast' or 'reasoning' model without hardcoding a specific AI vendor. Switching
between Google Gemini and Groq only requires changing `.env`.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Literal

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

# Load variables from `.env` into environment once at module import time.
load_dotenv()

ModelTier = Literal["fast", "reasoning"]

# Session-scoped API key override so visitor keys in Streamlit never leak
# across concurrent users via process-global `os.environ`.
override_google_api_key: ContextVar[str | None] = ContextVar(
    "override_google_api_key", default=None
)

# Deterministic rubric weights (must sum to 1.0).
# Keeping weights in Python ensures the score calculation is 100% reproducible.
RUBRIC_WEIGHTS: dict[str, float] = {
    "must_have": 0.50,
    "seniority": 0.25,
    "nice_to_have": 0.15,
    "domain": 0.10,
}

# Limit GitHub README size per repo so we don't blow up free-tier TPM limits.
MAX_REPOS_TO_INSPECT: int = 5
MAX_README_CHARS: int = 1500
MAX_RESUME_CHARS: int = 15_000
MAX_REWRITE_RETRIES: int = 2
_PLACEHOLDER_KEY = "your_google_ai_studio_api_key_here"


_GROQ_PLACEHOLDER_KEY = "your_groq_api_key_here"


def _is_placeholder_key(value: str) -> bool:
    """Return True if an API key is empty or looks like an unreplaced template placeholder."""
    cleaned = (value or "").strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    return (
        cleaned in (_PLACEHOLDER_KEY, _GROQ_PLACEHOLDER_KEY)
        or lowered.startswith(("your_", "paste_your_"))
        or cleaned.endswith("...")
    )


def _resolve_google_api_key() -> str:
    """Return active Gemini API key from ContextVar override or environment."""
    session_key = (override_google_api_key.get() or "").strip()
    if session_key and not _is_placeholder_key(session_key):
        return session_key
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if _is_placeholder_key(env_key):
        return ""
    return env_key


def is_host_api_key_configured(provider: str | None = None) -> bool:
    """Return True if the active provider has a non-placeholder host API key."""
    active = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if active == "gemini":
        return not _is_placeholder_key(os.getenv("GOOGLE_API_KEY", ""))
    if active == "groq":
        return not _is_placeholder_key(os.getenv("GROQ_API_KEY", ""))
    return False


def is_serverless_runtime() -> bool:
    """Return True when running inside Vercel's 60s-capped serverless runtime."""
    return bool(os.getenv("VERCEL", "").strip())


def _build_groq_llm(
    temperature: float = 0.0,
    *,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> BaseChatModel:
    """Instantiate a bounded ChatGroq client for primary or failover execution."""
    from langchain_groq import ChatGroq

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if _is_placeholder_key(api_key):
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in `.env` or switch LLM_PROVIDER."
        )

    serverless = is_serverless_runtime()
    resolved_timeout = timeout if timeout is not None else (18.0 if serverless else 30.0)
    resolved_retries = max_retries if max_retries is not None else (2 if serverless else 3)

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        api_key=api_key,
        temperature=temperature,
        timeout=resolved_timeout,
        max_retries=resolved_retries,
    )


def _is_groq_failover_enabled() -> bool:
    """Return True if cross-provider Gemini-to-Groq failover is enabled and configured."""
    flag = os.getenv("ENABLE_GROQ_FAILOVER", "true").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return is_host_api_key_configured("groq")


def get_llm(tier: ModelTier = "fast", temperature: float | None = None) -> BaseChatModel:
    """Return a LangChain chat model for the configured provider and tier.

    Args:
        tier: 'fast' for extraction/formatting tasks; 'reasoning' for deeper
            critique and rewriting tasks.
        temperature: Optional sampling temperature. Left as `None` by default
            because newer Gemini 4 models use fixed sampling defaults and warn
            if `temperature` is passed explicitly. Groq defaults to 0.0.

    Raises:
        ValueError: If `LLM_PROVIDER` is unknown or required API keys are missing.
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = _resolve_google_api_key()
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Set it in `.env`/Secrets or enter one in the sidebar."
            )

        model_name = (
            os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
            if tier == "fast"
            else os.getenv("GEMINI_REASONING_MODEL", "gemini-3.6-flash")
        )
        gemini_timeout = 12.0 if is_serverless_runtime() else 20.0
        kwargs: dict[str, object] = {
            "model": model_name,
            "google_api_key": api_key,
            "timeout": gemini_timeout,
            "max_retries": 1,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)

    resolved_temp = 0.0 if temperature is None else temperature

    if provider == "groq":
        return _build_groq_llm(temperature=resolved_temp)

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. Choose 'gemini' or 'groq'."
    )


_GEMINI_FALLBACK_ORDER: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)


def is_auth_or_client_error(exc: Exception) -> bool:
    """Return True for credential or invalid-request errors that retries cannot fix."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (400, 401, 403):
        return True
    detail = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in detail
        for marker in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "invalid_argument",
            "authenticationerror",
            "permissiondenied",
            "unauthorized",
            "error code: 401",
            "error code: 403",
            "400 invalid_argument",
        )
    )


def invoke_structured(llm: BaseChatModel, schema: type, messages: list[object]):
    """Invoke `.with_structured_output(schema)` with selective multi-model & Groq failover.

    - Transient errors (`429`, `503`, timeouts) walk through backup Gemini models
      and optionally fail over to Groq (`openai/gpt-oss-120b`).
    - Auth/client errors (`400 API_KEY_INVALID`, `401`, `403`) skip redundant
      same-provider retries, never spend host Groq quota to rescue a bad visitor
      key, and report combined diagnostics if every attempt fails.
    """
    primary_runnable = llm.with_structured_output(schema)

    if not (
        isinstance(llm, BaseChatModel)
        and os.getenv("LLM_PROVIDER", "gemini").strip().lower() == "gemini"
    ):
        return primary_runnable.invoke(messages)

    primary_model = str(getattr(llm, "model", "")).removeprefix("models/") or "primary"
    env_fallback = os.getenv("GEMINI_FALLBACK_MODEL", "").strip().removeprefix("models/")

    candidates: list[str] = []
    for model_id in (env_fallback, *_GEMINI_FALLBACK_ORDER):
        if model_id and model_id != primary_model and model_id not in candidates:
            candidates.append(model_id)

    serverless = is_serverless_runtime()
    gemini_timeout = 12.0 if serverless else 20.0
    if serverless:
        candidates = candidates[:1]

    attempts: list[tuple[str, object]] = [(f"gemini:{primary_model}", lambda: primary_runnable)]
    api_key = _resolve_google_api_key()
    if candidates and api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        for model_id in candidates:
            attempts.append(
                (
                    f"gemini:{model_id}",
                    lambda mid=model_id: ChatGoogleGenerativeAI(
                        model=mid,
                        google_api_key=api_key,
                        timeout=gemini_timeout,
                        max_retries=1,
                    ).with_structured_output(schema),
                )
            )

    if _is_groq_failover_enabled():
        if serverless:
            attempts.append(
                (
                    "groq",
                    lambda: _build_groq_llm(
                        temperature=0.0, timeout=15.0, max_retries=1
                    ).with_structured_output(schema),
                )
            )
        else:
            attempts.append(
                ("groq", lambda: _build_groq_llm(temperature=0.0).with_structured_output(schema))
            )

    has_visitor_override = bool((override_google_api_key.get() or "").strip())
    failures: list[str] = []
    first_exc: Exception | None = None
    skip_gemini_backups = False

    for label, build_runnable in attempts:
        if skip_gemini_backups and label.startswith("gemini:"):
            continue

        try:
            runnable = build_runnable()
            return runnable.invoke(messages)
        except Exception as exc:
            if first_exc is None:
                first_exc = exc
            failures.append(f"{label} -> {type(exc).__name__}: {str(exc)[:180]}")

            if is_auth_or_client_error(exc) and label.startswith("gemini:"):
                skip_gemini_backups = True
                if has_visitor_override:
                    # Do not fall back onto host Groq quota when a visitor supplied a bad key.
                    raise

    if len(failures) == 1 and first_exc is not None:
        raise first_exc
    raise RuntimeError("All LLM attempts failed: " + " | ".join(failures)) from first_exc
