"""Node 6: Deterministic anti-hallucination guardrail for rewritten bullets.

Why enforce this in pure Python instead of trusting prompts alone?
LLMs frequently "helpfully" invent fake resume metrics like "improved API
latency by 40%". This node extracts all numeric tokens from the original resume
and verifies that no new, ungrounded numbers appear in `rewrites`. If fake
numbers appear, LangGraph routes back to `rewrite_coach` with exact feedback.
"""

from __future__ import annotations

import re
from typing import Literal

from src.config import MAX_REWRITE_RETRIES
from src.models import ReviewState

_BRACKETED_PLACEHOLDER_RE = re.compile(r"\[[^\]]*\]")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?:%|(?:[xXkKmMbB]\b))?")


def _normalize_commas(text: str) -> str:
    """Turn '10,000' into '10000' so formatted numbers match unformatted ones."""
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def _extract_baseline_numbers(source_text: str) -> set[str]:
    """Extract all grounded numeric tokens (and their bare numeric cores) from resume."""
    normalized = _normalize_commas(source_text)
    allowed: set[str] = set()
    for match in _NUMERIC_TOKEN_RE.finditer(normalized):
        token = match.group(0).lower()
        allowed.add(token)
        # If the resume says '35%', both '35%' and '35' are grounded;
        # if it only says '35', '35%' will still be rejected.
        allowed.add(token.rstrip("%xkmb"))
    return allowed


def find_ungrounded_numbers(rewrite_text: str, baseline_text: str) -> list[str]:
    """Return sorted list of numeric tokens in `rewrite_text` absent from `baseline_text`.

    Bracketed placeholders (e.g., `[X%]`, `[N users]`, `[10-20%]`) are stripped
    from `rewrite_text` before scanning so placeholder hints do not trigger false alarms.
    """
    allowed = _extract_baseline_numbers(baseline_text)
    scrubbed_rewrite = _normalize_commas(_BRACKETED_PLACEHOLDER_RE.sub(" ", rewrite_text))

    ungrounded: set[str] = set()
    for match in _NUMERIC_TOKEN_RE.finditer(scrubbed_rewrite):
        token = match.group(0).lower()
        if token not in allowed:
            ungrounded.add(match.group(0))
    return sorted(ungrounded)


def guardrail_check_node(state: ReviewState) -> dict[str, object]:
    """LangGraph node validating that `rewrites` contain zero fabricated numbers."""
    rewrites = state.get("rewrites") or []
    if not rewrites:
        return {"guardrail_passed": True, "guardrail_feedback": None}

    baseline_text = (state.get("raw_resume_text") or "").strip()
    if not baseline_text and state.get("parsed_resume") is not None:
        baseline_text = state["parsed_resume"].model_dump_json()

    all_ungrounded: set[str] = set()
    for item in rewrites:
        found = find_ungrounded_numbers(item.rewritten_xyz, baseline_text)
        all_ungrounded.update(found)

    if all_ungrounded:
        offending = ", ".join(sorted(all_ungrounded))
        return {
            "guardrail_passed": False,
            "guardrail_feedback": (
                f"Found ungrounded numeric value(s) not present in original resume: "
                f"{offending}. Replace them with placeholders like [X%] or [N]."
            ),
        }

    return {"guardrail_passed": True, "guardrail_feedback": None}


def route_after_guardrail(state: ReviewState) -> Literal["rewrite_coach", "compile_report"]:
    """Conditional edge router: retry rewrites up to MAX_REWRITE_RETRIES total attempts."""
    if state.get("guardrail_passed", True):
        return "compile_report"

    attempts = state.get("rewrite_attempts", 0)
    if attempts < MAX_REWRITE_RETRIES:
        return "rewrite_coach"

    return "compile_report"
