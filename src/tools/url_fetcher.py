"""Safe public URL fetcher for Google Drive resumes and Job Posting pages.

Why isolate URL fetching here instead of inside Streamlit or LangGraph nodes?
1. Security (SSRF prevention): Validates every URL and every HTTP redirect hop
   against private/loopback/link-local IP ranges before fetching bytes.
2. Clean pre-graph adapter: Converts Google Drive/Docs links into PDF bytes for
   `parse_resume_pdf()` and extracts clean Job Description text (via Schema.org
   JSON-LD `JobPosting` first, then sanitized HTML fallback) before the graph runs.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from pydantic import BaseModel

from src.tools.pdf_parser import DEFAULT_MAX_PDF_BYTES, PDFExtractionResult, parse_resume_pdf

DnsResolver = Callable[[str], list[str]]

DEFAULT_MAX_HTML_BYTES = 2 * 1024 * 1024  # 2 MB
DEFAULT_MAX_JD_CHARS = 12_000
_MIN_EXTRACTED_JD_CHARS = 150
_MAX_REDIRECT_HOPS = 5

_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_DRIVE_FILE_PATH_RE = re.compile(r"/file/d/([A-Za-z0-9_-]+)", re.IGNORECASE)
_DOCS_PATH_RE = re.compile(r"/document/d/([A-Za-z0-9_-]+)", re.IGNORECASE)
_JSONLD_SCRIPT_RE = re.compile(
    r"<script[^>]*type\s*=\s*[\"']application/ld\+json[\"'][^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
_NEXT_DATA_SCRIPT_RE = re.compile(
    r"<script\b[^>]*\bid\s*=\s*[\"']__NEXT_DATA__[\"'][^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)
_DOVER_JOB_PATH_RE = re.compile(
    r"^/(?:apply/)?(?:([^/]+)/)?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/?$",
    re.IGNORECASE,
)

_IGNORED_HTML_TAGS = frozenset(
    {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside"}
)
_BLOCK_HTML_TAGS = frozenset(
    {"p", "div", "section", "article", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}
)


class PDFUrlFetchResult(BaseModel):
    """Result returned when loading a resume PDF from a public Drive/Docs/PDF URL."""

    source_url: str
    resolved_url: str
    extraction: PDFExtractionResult | None = None
    error: str | None = None


class JobFetchResult(BaseModel):
    """Result returned when scraping a Job Description from a public posting URL."""

    source_url: str
    resolved_url: str
    title: str | None = None
    company: str | None = None
    text: str = ""
    extraction_method: Literal["jsonld", "nextdata", "api", "html", "none"] = "none"
    error: str | None = None


def _default_dns_resolver(hostname: str) -> list[str]:
    """Resolve a hostname into unique IP address strings using OS DNS."""
    infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and sockaddr[0] not in ips:
            ips.append(str(sockaddr[0]))
    return ips


def validate_public_http_url(
    url: str,
    resolver: DnsResolver | None = None,
) -> str:
    """Validate that `url` is an http(s) URL resolving solely to public global IPs.

    Raises:
        ValueError: If the scheme, host, or resolved IP addresses are invalid or private.
    """
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Please enter a URL.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are supported.")

    hostname = (parsed.hostname or "").strip()
    if not hostname:
        raise ValueError("URL must include a valid domain name.")

    if hostname.lower() in {"localhost", "localhost.localdomain"} or hostname.lower().endswith(
        ".local"
    ):
        raise ValueError("Local or internal network URLs are blocked for security.")

    # Check raw IP literals immediately before DNS resolution.
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not literal_ip.is_global:
            raise ValueError("Private, loopback, or link-local IP addresses are blocked.")
        return cleaned

    resolve_fn = resolver or _default_dns_resolver
    try:
        resolved_ips = resolve_fn(hostname)
    except OSError as exc:
        raise ValueError(f"Could not resolve domain '{hostname}': {exc}") from exc

    if not resolved_ips:
        raise ValueError(f"Domain '{hostname}' did not resolve to any IP address.")

    for ip_str in resolved_ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise ValueError(f"Invalid resolved IP address for '{hostname}'.") from exc
        if not ip_obj.is_global:
            raise ValueError(
                f"Blocked non-public destination IP ({ip_str}) for domain '{hostname}'."
            )

    return cleaned


def _extract_drive_file_id(url: str) -> str | None:
    """Extract Google Drive file ID from `/file/d/<ID>`, `?id=<ID>`, or usercontent URLs."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in {"drive.google.com", "drive.usercontent.google.com"}:
        return None

    match = _DRIVE_FILE_PATH_RE.search(parsed.path)
    if match:
        return match.group(1)

    query_ids = parse_qs(parsed.query).get("id")
    if query_ids and query_ids[0].strip():
        return query_ids[0].strip()

    return None


def normalize_google_drive_url(url: str) -> str:
    """Rewrite Google Drive or Google Docs share links into direct PDF download URLs."""
    cleaned = url.strip()
    if not cleaned:
        return ""

    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()

    if host == "docs.google.com":
        doc_match = _DOCS_PATH_RE.search(parsed.path)
        if doc_match:
            doc_id = doc_match.group(1)
            return f"https://docs.google.com/document/d/{doc_id}/export?format=pdf"

    drive_id = _extract_drive_file_id(cleaned)
    if drive_id:
        return f"https://drive.google.com/uc?export=download&id={drive_id}"

    return cleaned


def _fetch_with_safe_redirects(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
    resolver: DnsResolver | None = None,
) -> tuple[str, httpx.Response]:
    """Fetch `url` while manually validating every redirect hop for SSRF safety."""
    current_url = validate_public_http_url(url, resolver=resolver)
    client_kwargs: dict[str, Any] = {
        "timeout": timeout,
        "follow_redirects": False,
        "headers": headers,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for _ in range(_MAX_REDIRECT_HOPS + 1):
            with client.stream("GET", current_url) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError("Received redirect without a Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = validate_public_http_url(next_url, resolver=resolver)
                    continue

                content_length = response.headers.get("content-length")
                if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                    raise ValueError(
                        f"File exceeds the {max_bytes // (1024 * 1024)} MB safety download limit."
                    )

                chunks = bytearray()
                for chunk in response.iter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > max_bytes:
                        raise ValueError(
                            f"Downloaded content exceeds the {max_bytes // (1024 * 1024)} MB safety limit."
                        )

                # `iter_bytes()` already decompressed gzip/deflate/br streams, so strip
                # `content-encoding` before building the materialized Response to avoid
                # double-decompression `zlib Error -3` when reading `.content`/`.text`.
                clean_headers = response.headers.copy()
                clean_headers.pop("content-encoding", None)
                clean_headers.pop("content-length", None)
                materialized = httpx.Response(
                    status_code=response.status_code,
                    headers=clean_headers,
                    content=bytes(chunks),
                    request=response.request,
                )
                return current_url, materialized

    raise ValueError(f"Too many redirects (exceeded {_MAX_REDIRECT_HOPS} hops).")


def _looks_like_drive_confirm_page(html_text: str) -> bool:
    """Return True if Google returned a download-warning HTML interstitial rather than login."""
    lowered = html_text.lower()
    if "servicelogin" in lowered or "accounts.google.com" in lowered:
        return False
    return "drive.usercontent.google.com" in lowered or "confirm=" in lowered


def fetch_resume_from_url(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    transport: httpx.BaseTransport | None = None,
    resolver: DnsResolver | None = None,
) -> PDFUrlFetchResult:
    """Download a PDF resume from Google Drive, Google Docs, or a public PDF URL and parse it."""
    raw_url = url.strip()
    if not raw_url:
        return PDFUrlFetchResult(source_url=url, resolved_url="", error="Please enter a Drive or PDF URL.")

    try:
        validate_public_http_url(raw_url, resolver=resolver)
        resolved_url = normalize_google_drive_url(raw_url)
        final_url, response = _fetch_with_safe_redirects(
            resolved_url,
            headers={"User-Agent": _BROWSER_HEADERS["User-Agent"], "Accept": "application/pdf,*/*"},
            timeout=15.0,
            max_bytes=max_bytes,
            transport=transport,
            resolver=resolver,
        )
    except (ValueError, httpx.HTTPError) as exc:
        return PDFUrlFetchResult(source_url=url, resolved_url=raw_url, error=str(exc))

    # Retry once against Google's virus-scan confirm endpoint if Drive served an interstitial page.
    drive_id = _extract_drive_file_id(raw_url)
    content_type = response.headers.get("content-type", "").lower()
    if (
        drive_id
        and response.status_code == 200
        and not response.content.startswith(b"%PDF-")
        and "html" in content_type
        and _looks_like_drive_confirm_page(response.text)
    ):
        confirm_url = (
            f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"
        )
        try:
            final_url, response = _fetch_with_safe_redirects(
                confirm_url,
                headers={"User-Agent": _BROWSER_HEADERS["User-Agent"], "Accept": "application/pdf,*/*"},
                timeout=15.0,
                max_bytes=max_bytes,
                transport=transport,
                resolver=resolver,
            )
        except (ValueError, httpx.HTTPError) as exc:
            return PDFUrlFetchResult(source_url=url, resolved_url=confirm_url, error=str(exc))

    if response.status_code in (401, 403):
        return PDFUrlFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=(
                "Access denied (HTTP 401/403). Make sure Google Drive sharing is set to "
                "'Anyone with the link can view' or upload the PDF directly."
            ),
        )
    if response.status_code == 404:
        return PDFUrlFetchResult(
            source_url=url,
            resolved_url=final_url,
            error="File not found (HTTP 404). Double-check the Google Drive / Docs link.",
        )
    if response.status_code >= 400:
        return PDFUrlFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=f"Download failed with HTTP {response.status_code}.",
        )

    if not response.content.startswith(b"%PDF-"):
        return PDFUrlFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=(
                "The link did not return a downloadable PDF (it may be private, a .docx file, "
                "or a login page). Set Drive sharing to 'Anyone with the link can view' or "
                "upload the PDF directly."
            ),
        )

    try:
        extraction = parse_resume_pdf(response.content)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        return PDFUrlFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=f"Downloaded PDF could not be parsed: {exc}",
        )

    return PDFUrlFetchResult(
        source_url=url,
        resolved_url=final_url,
        extraction=extraction,
    )


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-readable-text extractor that strips boilerplate tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._ignore_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in _IGNORED_HTML_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return
        if tag_lower in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")
        elif tag_lower == "li":
            self._chunks.append("\n- ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in _IGNORED_HTML_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return
        if tag_lower in _BLOCK_HTML_TAGS or tag_lower == "li":
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0 and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        collapsed: list[str] = []
        for line in lines:
            if line:
                collapsed.append(line)
            elif collapsed and collapsed[-1] != "":
                collapsed.append("")
        return "\n".join(collapsed).strip()


def _html_to_clean_text(raw_html: str) -> str:
    """Convert raw HTML fragments or full pages into clean normalized plain text."""
    parser = _HTMLTextExtractor()
    parser.feed(html.unescape(raw_html))
    parser.close()
    return parser.get_text()


def _iter_jsonld_objects(node: Any) -> list[dict[str, Any]]:
    """Flatten nested JSON-LD dicts, lists, and `@graph` arrays."""
    items: list[dict[str, Any]] = []
    if isinstance(node, list):
        for child in node:
            items.extend(_iter_jsonld_objects(child))
    elif isinstance(node, dict):
        items.append(node)
        if "@graph" in node:
            items.extend(_iter_jsonld_objects(node["@graph"]))
    return items


def _is_job_posting_type(raw_type: Any) -> bool:
    if isinstance(raw_type, str):
        return raw_type.strip().lower() == "jobposting"
    if isinstance(raw_type, list):
        return any(isinstance(t, str) and t.strip().lower() == "jobposting" for t in raw_type)
    return False


def _format_job_fields(obj: dict[str, Any], max_chars: int) -> tuple[str | None, str | None, str]:
    """Format title, company, and job detail sections from a structured job dictionary."""
    title = str(obj.get("title") or obj.get("jobTitle") or "").strip() or None
    org = obj.get("hiringOrganization") or obj.get("company")
    company: str | None = None
    if isinstance(org, dict):
        company = str(org.get("name") or "").strip() or None
    elif isinstance(org, str):
        company = org.strip() or None

    sections: list[str] = []
    if title and company:
        sections.append(f"{title} — {company}")
    elif title:
        sections.append(title)

    for label, field_names in (
        ("Description", ("description", "descriptionHtml", "jobDescription")),
        ("Responsibilities", ("responsibilities",)),
        ("Qualifications", ("qualifications", "requirements")),
        ("Skills", ("skills",)),
    ):
        val = next((obj.get(name) for name in field_names if obj.get(name)), None)
        if not val:
            continue
        if isinstance(val, list):
            val_text = "\n".join(f"- {_html_to_clean_text(str(x))}" for x in val if x)
        else:
            val_text = _html_to_clean_text(str(val))
        if val_text:
            sections.append(f"{label}:\n{val_text}" if label != "Description" else val_text)

    combined = "\n\n".join(sections).strip()
    if len(combined) >= _MIN_EXTRACTED_JD_CHARS:
        return title, company, combined[:max_chars].rstrip()
    return None, None, ""


def _extract_jsonld_job_posting(raw_html: str, max_chars: int) -> tuple[str | None, str | None, str]:
    """Extract (title, company, formatted_text) from Schema.org JobPosting JSON-LD."""
    for script_body in _JSONLD_SCRIPT_RE.findall(raw_html):
        cleaned_body = script_body.strip()
        if not cleaned_body:
            continue
        try:
            payload = json.loads(cleaned_body)
        except json.JSONDecodeError:
            try:
                payload = json.loads(html.unescape(cleaned_body))
            except json.JSONDecodeError:
                continue

        for obj in _iter_jsonld_objects(payload):
            if not _is_job_posting_type(obj.get("@type")):
                continue
            title, company, formatted = _format_job_fields(obj, max_chars)
            if formatted:
                return title, company, formatted

    return None, None, ""


def _walk_dicts(node: Any) -> list[dict[str, Any]]:
    """Collect nested dictionaries recursively for Next.js `__NEXT_DATA__` inspection."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        found.append(node)
        for val in node.values():
            found.extend(_walk_dicts(val))
    elif isinstance(node, list):
        for item in node:
            found.extend(_walk_dicts(item))
    return found


def _extract_next_data_job_posting(
    raw_html: str, max_chars: int
) -> tuple[str | None, str | None, str]:
    """Extract job details embedded in Next.js `__NEXT_DATA__` JSON payloads."""
    job_desc_keys = ("descriptionHtml", "jobDescription", "description", "responsibilities", "qualifications")
    for script_body in _NEXT_DATA_SCRIPT_RE.findall(raw_html):
        cleaned_body = script_body.strip()
        if not cleaned_body:
            continue
        try:
            payload = json.loads(cleaned_body)
        except json.JSONDecodeError:
            continue

        for obj in _walk_dicts(payload):
            if not any(isinstance(obj.get(k), str) and len(obj.get(k, "")) >= 80 for k in job_desc_keys):
                continue
            title, company, formatted = _format_job_fields(obj, max_chars)
            if formatted:
                return title, company, formatted

    return None, None, ""


def _extract_dover_job_posting(
    raw_url: str,
    *,
    max_chars: int,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
    resolver: DnsResolver | None = None,
) -> JobFetchResult | None:
    """Fetch public Dover job postings via Dover's unauthenticated careers JSON endpoints."""
    parsed = urlparse(raw_url)
    host = (parsed.hostname or "").lower()
    if host not in ("jobs.dover.com", "app.dover.com"):
        return None
    match = _DOVER_JOB_PATH_RE.match(parsed.path or "")
    if not match:
        return None

    slug, job_id = match.group(1), match.group(2)
    api_headers = {
        "User-Agent": _BROWSER_HEADERS["User-Agent"],
        "Accept": "application/json",
    }
    jd_api_url = f"https://app.dover.com/api/v1/jobs/{job_id}/get_job_description"
    try:
        _, jd_resp = _fetch_with_safe_redirects(
            jd_api_url,
            headers=api_headers,
            timeout=8.0,
            max_bytes=max_bytes,
            transport=transport,
            resolver=resolver,
        )
    except (ValueError, httpx.HTTPError):
        return None

    if jd_resp.status_code != 200:
        return None
    try:
        jd_payload = jd_resp.json()
    except (ValueError, TypeError):
        return None
    if not isinstance(jd_payload, dict):
        return None

    body_parts: list[str] = []
    for key in ("user_facing_description", "user_provided_description"):
        val = jd_payload.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = _html_to_clean_text(val)
            if cleaned:
                body_parts.append(cleaned)
                break

    if not body_parts and isinstance(jd_payload.get("generated_description"), dict):
        gen = jd_payload["generated_description"]
        for sec_key in (
            "about_the_role",
            "job_mandates",
            "qualifications",
            "about_the_company",
            "additional_information",
        ):
            sec_val = gen.get(sec_key)
            if isinstance(sec_val, str) and sec_val.strip():
                body_parts.append(_html_to_clean_text(sec_val))

    body_text = "\n\n".join(p for p in body_parts if p).strip()
    if len(body_text) < _MIN_EXTRACTED_JD_CHARS:
        return None

    company: str | None = None
    title: str | None = None
    if slug:
        try:
            _, slug_resp = _fetch_with_safe_redirects(
                f"https://app.dover.com/api/v1/careers-page-slug/{slug}",
                headers=api_headers,
                timeout=6.0,
                max_bytes=max_bytes,
                transport=transport,
                resolver=resolver,
            )
            if slug_resp.status_code == 200:
                slug_data = slug_resp.json()
                if isinstance(slug_data, dict):
                    company = str(slug_data.get("name") or "").strip() or None
                    client_id = str(slug_data.get("id") or "").strip()
                    if client_id:
                        _, jobs_resp = _fetch_with_safe_redirects(
                            f"https://app.dover.com/api/v1/careers-page/{client_id}/jobs",
                            headers=api_headers,
                            timeout=6.0,
                            max_bytes=max_bytes,
                            transport=transport,
                            resolver=resolver,
                        )
                        if jobs_resp.status_code == 200:
                            jobs_data = jobs_resp.json()
                            items = (
                                jobs_data.get("results", [])
                                if isinstance(jobs_data, dict)
                                else jobs_data
                            )
                            if isinstance(items, list):
                                for job_item in items:
                                    if isinstance(job_item, dict) and str(job_item.get("id") or "").lower() == job_id.lower():
                                        title = str(job_item.get("title") or "").strip() or None
                                        break
        except (ValueError, httpx.HTTPError, TypeError):
            pass

    header = ""
    first_line = body_text.splitlines()[0].lower() if body_text else ""
    if title and title.lower() not in first_line:
        header = f"{title} — {company}" if company else title
    elif company and company.lower() not in first_line:
        header = company

    full_text = f"{header}\n\n{body_text}" if header else body_text
    return JobFetchResult(
        source_url=raw_url,
        resolved_url=raw_url,
        title=title,
        company=company,
        text=full_text[:max_chars].rstrip(),
        extraction_method="api",
    )


def _looks_like_boilerplate_shell(cleaned_text: str) -> bool:
    """Detect client-side SPA marketing/crawler shells that contain no real job text."""
    lowered = cleaned_text.lower()
    return "this is the dover web app" in lowered and "dover is a recruiting platform" in lowered


def fetch_job_description(
    url: str,
    *,
    max_chars: int = DEFAULT_MAX_JD_CHARS,
    max_html_bytes: int = DEFAULT_MAX_HTML_BYTES,
    transport: httpx.BaseTransport | None = None,
    resolver: DnsResolver | None = None,
) -> JobFetchResult:
    """Fetch and clean a Job Description from a public job-posting URL."""
    raw_url = url.strip()
    if not raw_url:
        return JobFetchResult(source_url=url, resolved_url="", error="Please enter a job link URL.")

    try:
        validate_public_http_url(raw_url, resolver=resolver)
    except ValueError as exc:
        return JobFetchResult(source_url=url, resolved_url=raw_url, error=str(exc))

    dover_res = _extract_dover_job_posting(
        raw_url,
        max_chars=max_chars,
        max_bytes=max_html_bytes,
        transport=transport,
        resolver=resolver,
    )
    if dover_res is not None:
        return dover_res

    try:
        final_url, response = _fetch_with_safe_redirects(
            raw_url,
            headers=_BROWSER_HEADERS,
            timeout=12.0,
            max_bytes=max_html_bytes,
            transport=transport,
            resolver=resolver,
        )
    except (ValueError, httpx.HTTPError) as exc:
        return JobFetchResult(source_url=url, resolved_url=raw_url, error=str(exc))

    if response.status_code in (401, 403, 429, 999):
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=(
                f"This site blocked automated fetching (HTTP {response.status_code} — common on "
                "LinkedIn, Indeed, and login-walled boards). Copy-paste the JD text below "
                "instead; link fetching works best on Greenhouse, Lever, Ashby, and company career pages."
            ),
        )
    if response.status_code == 404:
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            error="Job posting returned HTTP 404 (not found or expired).",
        )
    if response.status_code >= 400:
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=f"Could not fetch job page (HTTP {response.status_code}).",
        )

    content_type = response.headers.get("content-type", "").lower()
    if content_type and not any(t in content_type for t in ("html", "text/plain", "xhtml")):
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=f"Expected a webpage, got content-type '{content_type}'. Copy-paste the JD text instead.",
        )

    raw_html = response.text
    title, company, jsonld_text = _extract_jsonld_job_posting(raw_html, max_chars=max_chars)
    if jsonld_text:
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            title=title,
            company=company,
            text=jsonld_text,
            extraction_method="jsonld",
        )

    nd_title, nd_company, next_text = _extract_next_data_job_posting(raw_html, max_chars=max_chars)
    if next_text:
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            title=nd_title,
            company=nd_company,
            text=next_text,
            extraction_method="nextdata",
        )

    cleaned_text = _html_to_clean_text(raw_html)
    if len(cleaned_text) < _MIN_EXTRACTED_JD_CHARS or _looks_like_boilerplate_shell(cleaned_text):
        return JobFetchResult(
            source_url=url,
            resolved_url=final_url,
            error=(
                "Could not extract enough job text (the page likely requires JavaScript or login). "
                "Please copy-paste the Job Description directly below."
            ),
        )

    return JobFetchResult(
        source_url=url,
        resolved_url=final_url,
        text=cleaned_text[:max_chars].rstrip(),
        extraction_method="html",
    )
