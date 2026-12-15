"""Node 1: Parse raw resume text and links into a structured `ParsedResume`.

Why isolate parsing in its own node?
1. Downstream nodes (JD matcher, Hiring Manager, Rewrite Coach) receive clean
   typed JSON instead of noisy PDF formatting.
2. Deterministic Python post-processing guarantees embedded PDF hyperlinks and
   GitHub usernames are never dropped by the LLM.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import MAX_RESUME_CHARS, get_llm, invoke_structured
from src.models import ParsedResume, ReviewState
from src.tools.github_client import normalize_github_username
from src.tools.pdf_parser import extract_github_username

_PARSE_SYSTEM_PROMPT = """You are a precise, strictly factual resume parser.
Extract structured data ONLY from the provided resume text and extracted links.
Rules:
- Never invent skills, employers, dates, metrics, or project details.
- Preserve bullet points closely as written on the resume.
- Include every URL from the extracted links list in `links`.
- If a field has no information on the resume, return an empty list (or None)."""


def _merge_unique(first: list[str], second: list[str]) -> list[str]:
    """Combine two URL lists without duplicates while preserving order."""
    seen: set[str] = set()
    merged: list[str] = []
    for item in [*first, *second]:
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


def parse_resume_node(state: ReviewState) -> dict[str, object]:
    """LangGraph node that extracts `ParsedResume` and resolves `github_username`."""
    raw_text = state.get("raw_resume_text", "").strip()[:MAX_RESUME_CHARS]
    if not raw_text:
        raise ValueError("`raw_resume_text` is empty; cannot parse resume.")

    extracted_links = state.get("extracted_links", [])
    links_block = "\n".join(f"- {url}" for url in extracted_links) or "(none)"

    parsed: ParsedResume = invoke_structured(
        get_llm(tier="fast"),
        ParsedResume,
        [
            SystemMessage(content=_PARSE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Extracted PDF Hyperlinks:\n{links_block}\n\n"
                    f"Resume Text:\n{raw_text}"
                )
            ),
        ],
    )

    # Deterministically ensure all PDF annotation links & GitHub handle survive.
    merged_links = _merge_unique(extracted_links, parsed.links)
    deterministic_github = extract_github_username(merged_links, raw_text)
    explicit_raw = (state.get("github_username") or "").strip()
    explicit_github = normalize_github_username(explicit_raw) or None if explicit_raw else None
    resolved_github = explicit_github or deterministic_github or parsed.detected_github_username

    parsed = parsed.model_copy(
        update={
            "links": merged_links,
            "detected_github_username": deterministic_github or parsed.detected_github_username,
        }
    )

    return {
        "parsed_resume": parsed,
        "github_username": resolved_github,
    }
