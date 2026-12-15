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


def _resolve_google_api_key() -> str:
    """Return active Gemini API key from ContextVar override or environment."""
    session_key = (override_google_api_key.get() or "").strip()
    if session_key:
        return session_key
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key == _PLACEHOLDER_KEY:
        return ""
    return env_key


_GROQ_PLACEHOLDER_KEY = "your_groq_api_key_here"


def is_host_api_key_configured(provider: str | None = None) -> bool:
    """Return True if the active provider has a non-placeholder host API key."""
    active = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if active == "gemini":
        env_key = os.getenv("GOOGLE_API_KEY", "").strip()
        return bool(env_key and env_key != _PLACEHOLDER_KEY)
    if active == "groq":
        env_key = os.getenv("GROQ_API_KEY", "").strip()
        return bool(env_key and env_key != _GROQ_PLACEHOLDER_KEY)
    return False


def _build_groq_llm(temperature: float = 0.0) -> BaseChatModel:
    """Instantiate a bounded ChatGroq client for primary or failover execution."""
    from langchain_groq import ChatGroq

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == _GROQ_PLACEHOLDER_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in `.env` or switch LLM_PROVIDER."
        )

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        api_key=api_key,
        temperature=temperature,
        timeout=30.0,
        max_retries=3,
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
        kwargs: dict[str, object] = {
            "model": model_name,
            "google_api_key": api_key,
            "timeout": 20.0,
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


def invoke_structured(llm: BaseChatModel, schema: type, messages: list[object]):
    """Invoke `.with_structured_output(schema)` with multi-model & Groq failover.

    If `LLM_PROVIDER=gemini` and the primary model hits a transient 503/504
    demand spike or rate limit, LangChain's `.with_fallbacks()` walks through
    distinct backup Gemini models (`GEMINI_FALLBACK_MODEL` + `_GEMINI_FALLBACK_ORDER`)
    and finally falls back to Groq (`openai/gpt-oss-120b`) when `GROQ_API_KEY` is configured.
    """
    primary = llm.with_structured_output(schema)

    if (
        isinstance(llm, BaseChatModel)
        and os.getenv("LLM_PROVIDER", "gemini").strip().lower() == "gemini"
    ):
        primary_model = str(getattr(llm, "model", "")).removeprefix("models/")
        env_fallback = os.getenv("GEMINI_FALLBACK_MODEL", "").strip().removeprefix("models/")

        candidates: list[str] = []
        for model_id in (env_fallback, *_GEMINI_FALLBACK_ORDER):
            if model_id and model_id != primary_model and model_id not in candidates:
                candidates.append(model_id)

        backups: list[object] = []
        api_key = _resolve_google_api_key()
        if candidates and api_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            backups.extend(
                ChatGoogleGenerativeAI(
                    model=model_id,
                    google_api_key=api_key,
                    timeout=20.0,
                    max_retries=1,
                ).with_structured_output(schema)
                for model_id in candidates
            )

        if _is_groq_failover_enabled():
            backups.append(_build_groq_llm(temperature=0.0).with_structured_output(schema))

        if backups:
            primary = primary.with_fallbacks(backups)

    return primary.invoke(messages)
