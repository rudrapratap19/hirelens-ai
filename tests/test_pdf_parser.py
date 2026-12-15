"""Unit tests for the PyMuPDF resume parser (`src/tools/pdf_parser.py`)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.tools.pdf_parser import extract_github_username, parse_resume_pdf


def _build_sample_pdf_bytes(
    text: str,
    links: list[tuple[pymupdf.Rect, str]] | None = None,
) -> bytes:
    """Create an in-memory PDF for deterministic testing without external files."""
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    for rect, uri in links or []:
        page.insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": uri})
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_parse_pdf_from_path_and_bytes(tmp_path: Path) -> None:
    """Both file-path and in-memory bytes inputs should extract text and links cleanly."""
    link_rect = pymupdf.Rect(70, 80, 200, 105)
    pdf_bytes = _build_sample_pdf_bytes(
        text="Jane Doe\nPython & LangGraph Engineer\nGitHub Profile",
        links=[(link_rect, "https://github.com/janedoe")],
    )

    pdf_file = tmp_path / "sample_resume.pdf"
    pdf_file.write_bytes(pdf_bytes)

    from_path = parse_resume_pdf(pdf_file)
    from_bytes = parse_resume_pdf(pdf_bytes)

    for result in (from_path, from_bytes):
        assert "Jane Doe" in result.raw_text
        assert "https://github.com/janedoe" in result.extracted_links
        assert result.detected_github_username == "janedoe"
        assert result.page_count == 1


def test_extract_github_username_ignores_reserved_paths() -> None:
    """Non-profile GitHub URLs like /features or /orgs should not match as usernames."""
    links = [
        "https://github.com/features",
        "https://github.com/topics/python",
        "https://github.com/rudra-dev/agentic-demo",
    ]
    assert extract_github_username(links) == "rudra-dev"


def test_parse_pdf_raises_on_empty_text_layer() -> None:
    """A PDF with no selectable text (like a raw scan) should fail loudly."""
    empty_pdf_bytes = _build_sample_pdf_bytes(text="")
    with pytest.raises(ValueError, match="No selectable text"):
        parse_resume_pdf(empty_pdf_bytes)


def test_parse_pdf_raises_on_missing_file(tmp_path: Path) -> None:
    """A nonexistent file path should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        parse_resume_pdf(tmp_path / "does_not_exist.pdf")
