"""Unit tests for the multi-provider LLM factory (`src/config.py`)."""

from __future__ import annotations

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

from src.config import (
    get_llm,
    invoke_structured,
    is_host_api_key_configured,
    override_google_api_key,
)


def test_is_host_api_key_configured_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Host key check validates the active provider's real key and rejects placeholders."""
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_ai_studio_api_key_here")
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    assert is_host_api_key_configured("gemini") is False
    assert is_host_api_key_configured("groq") is False

    monkeypatch.setenv("GOOGLE_API_KEY", "real-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "real-groq-key")
    assert is_host_api_key_configured("gemini") is True
    assert is_host_api_key_configured("groq") is True
    assert is_host_api_key_configured("unknown") is False


def test_get_llm_gemini_uses_contextvar_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """ContextVar override takes precedence over environment GOOGLE_API_KEY."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "host-key-123")

    token = override_google_api_key.set("visitor-key-456")
    try:
        llm = get_llm(tier="fast")
    finally:
        override_google_api_key.reset(token)

    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.google_api_key.get_secret_value() == "visitor-key-456"


def test_get_llm_groq_configures_timeout_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groq factory builds ChatGroq with bounded timeout and 429 retry budget."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    llm = get_llm(tier="reasoning")

    assert isinstance(llm, ChatGroq)
    assert llm.model_name == "openai/gpt-oss-120b"
    assert llm.request_timeout == 30.0
    assert llm.max_retries == 3


def test_get_llm_rejects_missing_groq_key_and_removed_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing Groq key and removed/unsupported providers raise clear ValueError."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    with pytest.raises(ValueError, match="GROQ_API_KEY is missing"):
        get_llm()

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER='ollama'"):
        get_llm()


class _DemoSchema(BaseModel):
    status: str


class _FailingChatModel(BaseChatModel):
    """Minimal BaseChatModel stub whose structured runnable raises 503."""

    model: str = "gemini-3.5-flash-lite"

    @property
    def _llm_type(self) -> str:
        return "failing-stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(self, schema, **kwargs):
        def _boom(_messages):
            raise RuntimeError("503 UNAVAILABLE")

        return RunnableLambda(_boom)


def test_invoke_structured_falls_back_from_gemini_to_groq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all Gemini models fail and GROQ_API_KEY is set, invoke_structured fails over to Groq."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_ai_studio_api_key_here")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("ENABLE_GROQ_FAILOVER", "true")

    class _FakeGroqBackup:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _msgs: _DemoSchema(status="from-groq"))

    monkeypatch.setattr("src.config._build_groq_llm", lambda temperature=0.0: _FakeGroqBackup())

    result = invoke_structured(_FailingChatModel(), _DemoSchema, [("human", "ping")])
    assert result == _DemoSchema(status="from-groq")


def test_invoke_structured_skips_groq_failover_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Groq failover is skipped when ENABLE_GROQ_FAILOVER=false or GROQ_API_KEY is missing."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_ai_studio_api_key_here")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("ENABLE_GROQ_FAILOVER", "false")

    with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
        invoke_structured(_FailingChatModel(), _DemoSchema, [("human", "ping")])

    monkeypatch.setenv("ENABLE_GROQ_FAILOVER", "true")
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
        invoke_structured(_FailingChatModel(), _DemoSchema, [("human", "ping")])
