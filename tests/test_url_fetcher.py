"""Unit tests for SSRF protection, Google Drive resume links, and Job Link scraping."""

from __future__ import annotations

import json

import httpx
import pymupdf
import pytest

from src.tools.url_fetcher import (
    fetch_job_description,
    fetch_resume_from_url,
    normalize_google_drive_url,
    validate_public_http_url,
)


def _public_resolver(_host: str) -> list[str]:
    return ["93.184.216.34"]


_PUBLIC_RESOLVER = _public_resolver


def _build_pdf_bytes(text: str, link_uri: str | None = None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    if link_uri:
        page.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(70, 80, 220, 105),
                "uri": link_uri,
            }
        )
    data = doc.tobytes()
    doc.close()
    return data


def test_validate_public_http_url_blocks_ssrf_targets() -> None:
    """Blocks non-HTTP schemes, localhost, metadata IPs, private CIDRs, and loopback DNS."""
    for bad_url in (
        "",
        "file:///etc/passwd",
        "ftp://example.com/file.pdf",
        "http://localhost:8501",
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://[::1]/",
    ):
        with pytest.raises(ValueError):
            validate_public_http_url(bad_url, resolver=_PUBLIC_RESOLVER)

    with pytest.raises(ValueError, match="non-public destination IP"):
        validate_public_http_url("https://evil.example.com", resolver=lambda _h: ["192.168.1.10"])

    assert (
        validate_public_http_url("https://boards.greenhouse.io/acme/jobs/1", resolver=_PUBLIC_RESOLVER)
        == "https://boards.greenhouse.io/acme/jobs/1"
    )


def test_normalize_google_drive_and_docs_urls() -> None:
    """Converts Drive view/open/uc and Google Docs edit URLs into PDF export links."""
    assert (
        normalize_google_drive_url("https://drive.google.com/file/d/1AbCdEf123/view?usp=sharing")
        == "https://drive.google.com/uc?export=download&id=1AbCdEf123"
    )
    assert (
        normalize_google_drive_url("https://drive.google.com/open?id=XYZ_987")
        == "https://drive.google.com/uc?export=download&id=XYZ_987"
    )
    assert (
        normalize_google_drive_url("https://docs.google.com/document/d/DocId42/edit?tab=t.0")
        == "https://docs.google.com/document/d/DocId42/export?format=pdf"
    )
    assert (
        normalize_google_drive_url("https://example.com/resume.pdf")
        == "https://example.com/resume.pdf"
    )


def test_fetch_resume_from_url_parses_drive_pdf_and_confirm_interstitial() -> None:
    """Follows Drive confirm fallback and extracts PDF text + hidden GitHub handle."""
    pdf_bytes = _build_pdf_bytes(
        "Alex Rivera\nSenior Python & LangGraph Engineer",
        link_uri="https://github.com/alexrivera",
    )
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "drive.google.com" in str(request.url):
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text='<html><form action="https://drive.usercontent.google.com/download?confirm=t"></form></html>',
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=pdf_bytes,
        )

    res = fetch_resume_from_url(
        "https://drive.google.com/file/d/file999/view?usp=sharing",
        transport=httpx.MockTransport(_handler),
        resolver=_PUBLIC_RESOLVER,
    )
    assert res.error is None
    assert res.extraction is not None
    assert "Alex Rivera" in res.extraction.raw_text
    assert res.extraction.detected_github_username == "alexrivera"
    assert len(calls) == 2
    assert "confirm=t" in calls[1]


def test_fetch_resume_from_url_handles_private_html_size_limit_and_ssrf_redirect() -> None:
    """Rejects private login HTML, oversized files, and redirects pointing to 127.0.0.1."""
    private_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><a href='https://accounts.google.com/ServiceLogin'>Sign in</a></html>",
        )
    )
    private_res = fetch_resume_from_url(
        "https://drive.google.com/file/d/priv123/view",
        transport=private_transport,
        resolver=_PUBLIC_RESOLVER,
    )
    assert private_res.extraction is None
    assert private_res.error is not None and "Anyone with the link" in private_res.error

    big_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, headers={"content-length": "99999999"}, content=b"")
    )
    big_res = fetch_resume_from_url(
        "https://example.com/huge.pdf",
        max_bytes=1024,
        transport=big_transport,
        resolver=_PUBLIC_RESOLVER,
    )
    assert big_res.error is not None and "limit" in big_res.error.lower()

    redirect_transport = httpx.MockTransport(
        lambda _req: httpx.Response(302, headers={"location": "http://127.0.0.1:8501/secret"})
    )
    redir_res = fetch_resume_from_url(
        "https://example.com/bounce.pdf",
        transport=redirect_transport,
        resolver=_PUBLIC_RESOLVER,
    )
    assert redir_res.error is not None and "blocked" in redir_res.error.lower()


def test_fetch_job_description_extracts_jsonld_with_escaped_quotes() -> None:
    """Extracts clean JobPosting fields from JSON-LD including list @type and HTML entities."""
    jsonld_payload = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": ["JobPosting"],
                "title": "Senior AI Engineer",
                "hiringOrganization": {"name": "HireLens Labs"},
                "description": (
                    "<p>Build &quot;production&quot; LangGraph multi-agent workflows with Python, "
                    "Pydantic v2, fast REST APIs, and deterministic evaluation suites.</p>"
                ),
                "qualifications": "<ul><li>4+ years Python</li><li>LLM evaluation pipelines</li></ul>",
            }
        ],
    }
    html_doc = (
        "<html><head>"
        f'<script type="application/ld+json">{json.dumps(jsonld_payload)}</script>'
        "</head><body><nav>Home Jobs</nav><p>Noise</p></body></html>"
    )

    res = fetch_job_description(
        "https://boards.greenhouse.io/hirelens/jobs/123",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=html_doc)
        ),
        resolver=_PUBLIC_RESOLVER,
    )
    assert res.error is None
    assert res.extraction_method == "jsonld"
    assert res.title == "Senior AI Engineer"
    assert res.company == "HireLens Labs"
    assert 'Build "production" LangGraph multi-agent workflows' in res.text
    assert "- 4+ years Python" in res.text
    assert "Home Jobs" not in res.text


def test_fetch_job_description_html_fallback_bot_wall_and_js_shell() -> None:
    """Falls back to sanitized HTML text and cleanly reports 403 bot walls or JS shells."""
    clean_html = """
    <html>
      <head><style>.x{color:red}</style><script>console.log(1)</script></head>
      <body>
        <header>Company Careers Nav</header>
        <main>
          <h1>Backend Platform Engineer</h1>
          <p>We are hiring an engineer to scale distributed Python services, PostgreSQL pipelines,
          observability telemetry, and automated CI testing across cloud workloads.</p>
          <ul>
            <li>Design fault-tolerant microservices in Python</li>
            <li>Collaborate on API reliability and latency benchmarks</li>
          </ul>
        </main>
        <footer>Privacy Policy Terms</footer>
      </body>
    </html>
    """
    html_res = fetch_job_description(
        "https://careers.example.com/backend",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=clean_html)
        ),
        resolver=_PUBLIC_RESOLVER,
    )
    assert html_res.error is None
    assert html_res.extraction_method == "html"
    assert "Backend Platform Engineer" in html_res.text
    assert "Design fault-tolerant microservices" in html_res.text
    assert "Company Careers Nav" not in html_res.text
    assert "Privacy Policy" not in html_res.text
    assert "console.log" not in html_res.text

    blocked_res = fetch_job_description(
        "https://www.linkedin.com/jobs/view/12345",
        transport=httpx.MockTransport(lambda _req: httpx.Response(403, text="Forbidden")),
        resolver=_PUBLIC_RESOLVER,
    )
    assert blocked_res.error is not None and "blocked automated fetching" in blocked_res.error

    js_shell_res = fetch_job_description(
        "https://jobs.example.com/app",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, headers={"content-type": "text/html"}, text="<html><body><div id='root'></div></body></html>"
            )
        ),
        resolver=_PUBLIC_RESOLVER,
    )
    assert js_shell_res.error is not None and "copy-paste" in js_shell_res.error.lower()


def test_url_fetcher_aborts_chunked_oversized_stream_without_content_length() -> None:
    """Streaming guard aborts downloads exceeding max_bytes even when Content-Length is absent."""

    class _ChunkedStream(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(10):
                yield b"X" * 512

    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, stream=_ChunkedStream())
    )
    res = fetch_job_description(
        "https://careers.example.com/huge",
        max_html_bytes=1024,
        transport=transport,
        resolver=_PUBLIC_RESOLVER,
    )
    assert res.error is not None and "limit" in res.error.lower()


def test_url_fetcher_handles_gzip_encoded_job_pages_without_double_decompress() -> None:
    """Strips content-encoding after iter_bytes() decompression so zlib Error -3 never occurs."""
    import gzip

    raw_html = (
        "<html><body><h1>AI Platform Engineer</h1>"
        "<p>Build distributed Python, FastAPI, PostgreSQL, and LangGraph multi-agent services "
        "with automated CI/CD, observability, and deterministic rubric evaluation pipelines.</p>"
        "</body></html>"
    )
    compressed = gzip.compress(raw_html.encode("utf-8"))
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"content-type": "text/html", "content-encoding": "gzip"},
            content=compressed,
        )
    )
    res = fetch_job_description(
        "https://jobs.dover.com/Stimuler/123",
        transport=transport,
        resolver=_PUBLIC_RESOLVER,
    )
    assert res.error is None
    assert res.extraction_method == "html"
    assert "AI Platform Engineer" in res.text


def test_url_fetcher_extracts_nextjs_next_data_job_posting() -> None:
    """Extracts structured job details from Next.js `__NEXT_DATA__` payloads."""
    next_payload = {
        "props": {
            "pageProps": {
                "job": {
                    "title": "Founding AI Engineer",
                    "company": {"name": "Stimuler"},
                    "descriptionHtml": (
                        "<p>Build voice AI evaluation pipelines, FastAPI microservices, "
                        "PostgreSQL analytics, and LLM agent observability for millions of learners.</p>"
                    ),
                    "requirements": "<ul><li>3+ years Python backend</li><li>Production LLM evals</li></ul>",
                }
            }
        }
    }
    html_doc = (
        "<html><head>"
        f'<script type="application/json" id="__NEXT_DATA__">{json.dumps(next_payload)}</script>'
        "</head><body><div id='__next'></div></body></html>"
    )
    res = fetch_job_description(
        "https://jobs.dover.com/Stimuler/123",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=html_doc)
        ),
        resolver=_PUBLIC_RESOLVER,
    )
    assert res.error is None
    assert res.extraction_method == "nextdata"
    assert res.title == "Founding AI Engineer"
    assert res.company == "Stimuler"
    assert "Build voice AI evaluation pipelines" in res.text
    assert "- 3+ years Python backend" in res.text


def test_url_fetcher_extracts_dover_api_job_posting_and_rejects_dover_spa_shell() -> None:
    """Fetches public Dover ATS postings via Dover API and rejects generic Dover marketing shell."""
    job_uuid = "a432069e-4a77-407b-b21e-84328059f424"

    def _dover_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if f"/api/v1/jobs/{job_uuid}/get_job_description" in url_str:
            return httpx.Response(
                200,
                json={
                    "user_provided_description": (
                        "<h1>Flutter Developer Intern — Stimuler</h1>"
                        "<p>Work on our consumer speech AI mobile app serving 4M+ users globally.</p>"
                        "<ul><li>Strong Dart and Flutter fundamentals</li><li>REST API integration</li></ul>"
                    )
                },
            )
        if "/api/v1/careers-page-slug/Stimuler" in url_str:
            return httpx.Response(200, json={"id": "client-1", "name": "Stimuler"})
        if "/api/v1/careers-page/client-1/jobs" in url_str:
            return httpx.Response(200, json=[{"id": job_uuid, "title": "Flutter Intern"}])
        return httpx.Response(404)

    res = fetch_job_description(
        f"https://jobs.dover.com/Stimuler/{job_uuid}",
        transport=httpx.MockTransport(_dover_handler),
        resolver=_PUBLIC_RESOLVER,
    )
    assert res.error is None
    assert res.extraction_method == "api"
    assert res.company == "Stimuler"
    assert res.title == "Flutter Intern"
    assert "consumer speech AI mobile app" in res.text

    # When Dover API is unavailable and HTML fallback sees only Dover's hidden crawler boilerplate, reject cleanly
    shell_html = (
        "<html><body><main>"
        "<h1>Dover</h1>"
        "<p>This is the Dover web app, where hiring teams and recruiters sign in. "
        "Dover is a recruiting platform: a free AI-powered applicant tracking system (ATS) "
        "and a marketplace of vetted fractional recruiters and experts.</p>"
        "<ul><li>Dover website</li><li>Pricing</li><li>Free ATS</li></ul>"
        "</main></body></html>"
    )
    shell_res = fetch_job_description(
        "https://jobs.dover.com/Stimuler/other",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=shell_html)
        ),
        resolver=_PUBLIC_RESOLVER,
    )
    assert shell_res.error is not None and "copy-paste" in shell_res.error.lower()
