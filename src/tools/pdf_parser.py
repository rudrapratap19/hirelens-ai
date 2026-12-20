"""Layout-aware PDF text and hyperlink extraction using PyMuPDF (`fitz`).

Why PyMuPDF instead of simpler PDF readers?
1. Multi-column resumes often scramble reading order in naive text extractors;
   `sort=True` orders text blocks cleanly.
2. Many candidates embed their GitHub or LinkedIn URLs as clickable hyperlinks
   behind words like "GitHub" rather than printing the full URL in visible text.
   `page.get_links()` captures those hidden URIs.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

DEFAULT_MAX_PDF_BYTES = 4 * 1024 * 1024  # 4 MB (fits under Vercel 4.5 MB limit)

# Regex matching URLs either with explicit scheme or bare github.com/linkedin.com paths
_URL_PATTERN = re.compile(
    r"(?:https?://[^\s<>()\"']+|(?:www\.)?(?:github|linkedin)\.com/[^\s<>()\"']+)",
    re.IGNORECASE,
)

# Top-level GitHub paths that are NOT user profiles
_GITHUB_RESERVED_PATHS = {
    "about",
    "collections",
    "enterprise",
    "explore",
    "features",
    "issues",
    "login",
    "marketplace",
    "orgs",
    "pricing",
    "pulls",
    "search",
    "settings",
    "signup",
    "sponsors",
    "topics",
    "trending",
}

_GITHUB_USER_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)(?:[/?#]|$)",
    re.IGNORECASE,
)


class PDFExtractionResult(BaseModel):
    """Output returned by parsing a candidate's resume PDF."""

    raw_text: str
    extracted_links: list[str] = Field(default_factory=list)
    detected_github_username: str | None = None
    page_count: int = Field(ge=1)


def extract_github_username(links: list[str], raw_text: str = "") -> str | None:
    """Return the first valid GitHub username found in extracted links or text."""
    candidates = [*links, *_URL_PATTERN.findall(raw_text)]
    for candidate in candidates:
        match = _GITHUB_USER_PATTERN.search(candidate.strip())
        if not match:
            continue
        username = match.group(1)
        if username.lower() not in _GITHUB_RESERVED_PATHS:
            return username
    return None


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate strings case-insensitively while preserving first-seen order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip().rstrip(".,;)")
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _extract_from_document(doc: pymupdf.Document) -> PDFExtractionResult:
    """Read text and link annotations across all pages of an open PyMuPDF document."""
    if doc.needs_pass or doc.is_encrypted:
        raise ValueError(
            "This PDF is password-protected or encrypted. Please export an unlocked text-based PDF."
        )
    if doc.page_count == 0:
        raise ValueError("The PDF contains 0 pages.")

    page_texts: list[str] = []
    annotation_links: list[str] = []

    for page in doc:
        text = page.get_text("text", sort=True)
        if text:
            page_texts.append(text.strip())

        for link in page.get_links():
            uri = link.get("uri")
            if isinstance(uri, str) and uri.strip():
                annotation_links.append(uri.strip())

    raw_text = "\n\n".join(page_texts).strip()
    if not raw_text:
        raise ValueError(
            "No selectable text was found in this PDF. "
            "It may be a scanned image PDF; please export a text-based PDF."
        )

    text_links = _URL_PATTERN.findall(raw_text)
    all_links = _dedupe_preserve_order([*annotation_links, *text_links])
    github_username = extract_github_username(all_links, raw_text)

    return PDFExtractionResult(
        raw_text=raw_text,
        extracted_links=all_links,
        detected_github_username=github_username,
        page_count=doc.page_count,
    )


def parse_resume_pdf(source: str | Path | bytes) -> PDFExtractionResult:
    """Extract text, hyperlinks, and GitHub handle from a PDF file path or raw bytes.

    Args:
        source: File path (`str` or `Path`) to a PDF on disk, or raw PDF `bytes`
            (for example, from Streamlit's `file_uploader`).

    Raises:
        FileNotFoundError: If a path is given and does not exist.
        ValueError: If the PDF has no pages or no selectable text.
    """
    if isinstance(source, (str, Path)):
        pdf_path = Path(source)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Resume PDF not found: {pdf_path}")
        if pdf_path.stat().st_size > DEFAULT_MAX_PDF_BYTES:
            raise ValueError(
                f"Resume PDF exceeds the {DEFAULT_MAX_PDF_BYTES // (1024 * 1024)} MB upload limit."
            )
        try:
            with pymupdf.open(pdf_path) as doc:
                return _extract_from_document(doc)
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise ValueError(
                "Could not read this file as a valid PDF (it may be corrupted or encrypted)."
            ) from exc

    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        if len(raw_bytes) > DEFAULT_MAX_PDF_BYTES:
            raise ValueError(
                f"Resume PDF exceeds the {DEFAULT_MAX_PDF_BYTES // (1024 * 1024)} MB upload limit."
            )
        try:
            with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
                return _extract_from_document(doc)
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise ValueError(
                "Could not read this file as a valid PDF (it may be corrupted or encrypted)."
            ) from exc

    raise TypeError(f"Expected str, Path, or bytes; got {type(source).__name__}.")
