"""Unit tests for the GitHub client and Day 4 cross-verifier node."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx

from src.config import MAX_README_CHARS, MAX_REPOS_TO_INSPECT
from src.models import GitHubVerification, ParsedResume
from src.nodes.github_node import inspect_github_node
from src.tools.github_client import fetch_github_snapshot


def _make_mock_transport(handlers: dict[str, tuple[int, str | dict | list]]) -> httpx.MockTransport:
    """Build an httpx.MockTransport mapping URL paths to (status_code, body)."""

    def _handler(request: httpx.Request) -> httpx.Response:
        key = request.url.path
        if key not in handlers:
            return httpx.Response(404, json={"message": "Not Found"})
        status, payload = handlers[key]
        if isinstance(payload, str):
            return httpx.Response(status, text=payload)
        return httpx.Response(status, content=json.dumps(payload), headers={"Content-Type": "application/json"})

    return httpx.MockTransport(_handler)


def test_fetch_github_snapshot_filters_forks_caps_and_truncates_readme() -> None:
    """Forks are skipped, repos capped at MAX_REPOS_TO_INSPECT, and READMEs truncated."""
    repos_payload = [
        {
            "name": "forked-lib",
            "full_name": "dev/forked-lib",
            "fork": True,
            "stargazers_count": 999,
            "pushed_at": "2026-10-01T00:00:00Z",
        },
        *[
            {
                "name": f"repo-{i}",
                "full_name": f"dev/repo-{i}",
                "fork": False,
                "description": f"Project {i}",
                "language": "Python",
                "stargazers_count": i * 10,
                "pushed_at": f"2026-0{i + 1}-01T00:00:00Z",
                "topics": ["langgraph", "ai"],
            }
            for i in range(7)
        ],
    ]
    long_readme = "# Big Repo\n" + ("A" * (MAX_README_CHARS + 500))

    transport = _make_mock_transport(
        {
            "/users/dev": (200, {"name": "Dev User", "bio": "AI Engineer", "public_repos": 8, "followers": 42}),
            "/users/dev/repos": (200, repos_payload),
            "/repos/dev/repo-6/readme": (200, long_readme),
        }
    )

    snapshot = fetch_github_snapshot("dev", token="", transport=transport)

    assert snapshot.error is None
    assert len(snapshot.repos) == MAX_REPOS_TO_INSPECT
    # Highest-star non-fork repo must come first, and the 999-star fork must be excluded.
    assert snapshot.repos[0].name == "dev/repo-6"
    assert all("forked-lib" not in r.name for r in snapshot.repos)
    assert len(snapshot.repos[0].readme_excerpt) <= MAX_README_CHARS + 20
    assert snapshot.repos[0].readme_excerpt.endswith("...[truncated]")


def test_fetch_github_snapshot_handles_404_gracefully() -> None:
    """Missing GitHub username returns structured error instead of raising."""
    transport = _make_mock_transport({})
    snapshot = fetch_github_snapshot("nonexistent-user", token="", transport=transport)

    assert snapshot.error is not None
    assert "404" in snapshot.error
    assert snapshot.repos == []


def test_fetch_github_snapshot_handles_rate_limit() -> None:
    """HTTP 403/429 returns a helpful message explaining GITHUB_TOKEN."""
    transport = _make_mock_transport({"/users/dev": (403, {"message": "API rate limit exceeded"})})
    snapshot = fetch_github_snapshot("dev", token="", transport=transport)

    assert snapshot.error is not None
    assert "rate limit" in snapshot.error.lower()


def test_inspect_github_node_skips_when_username_absent() -> None:
    """If github_username is None/empty, return github_report=None without calling API or LLM."""
    result = inspect_github_node(
        {"github_username": None, "parsed_resume": ParsedResume(candidate_name="Alex")}
    )
    assert result == {"github_report": None}


def test_inspect_github_node_handles_snapshot_error_without_llm() -> None:
    """If GitHub API returns an error, record it in inconsistencies without wasting an LLM call."""
    with patch("src.nodes.github_node.get_llm") as mock_get_llm, patch(
        "src.nodes.github_node.fetch_github_snapshot"
    ) as mock_fetch:
        mock_fetch.return_value.username = "baduser"
        mock_fetch.return_value.error = "GitHub user 'baduser' not found (404)."

        result = inspect_github_node(
            {
                "github_username": "baduser",
                "parsed_resume": ParsedResume(candidate_name="Alex"),
            }
        )

    mock_get_llm.assert_not_called()
    report = result["github_report"]
    assert isinstance(report, GitHubVerification)
    assert "404" in report.inconsistencies[0]


def test_inspect_github_node_cross_verifies_with_llm() -> None:
    """Valid snapshot feeds into structured LLM verification and preserves repo names."""
    fake_verification = GitHubVerification(
        username="wrong-name",
        analyzed_repos=["hallucinated/repo"],
        verified_skills=["Python"],
        undersold_projects=["dev/agent-eval: includes full pytest suite"],
        inconsistencies=[],
    )
    fake_structured = MagicMock()
    fake_structured.invoke.return_value = fake_verification
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with patch("src.nodes.github_node.get_llm", return_value=fake_llm), patch(
        "src.nodes.github_node.fetch_github_snapshot"
    ) as mock_fetch:
        mock_fetch.return_value.username = "realuser"
        mock_fetch.return_value.error = None
        mock_repo = MagicMock()
        mock_repo.name = "realuser/agent-eval"
        mock_fetch.return_value.repos = [mock_repo]

        result = inspect_github_node(
            {
                "github_username": "realuser",
                "parsed_resume": ParsedResume(candidate_name="Alex", skills=["Python"]),
            }
        )

    report = result["github_report"]
    assert isinstance(report, GitHubVerification)
    assert report.username == "realuser"
    assert report.analyzed_repos == ["realuser/agent-eval"]
    assert "Python" in report.verified_skills


def test_normalize_github_username_handles_urls_and_reserved_paths() -> None:
    """Full URLs, @handles, and trailing repo paths normalize cleanly; reserved paths reject."""
    from src.tools.github_client import normalize_github_username

    assert normalize_github_username("octocat") == "octocat"
    assert normalize_github_username(" @octocat ") == "octocat"
    assert normalize_github_username("https://github.com/octocat") == "octocat"
    assert normalize_github_username("https://github.com/octocat/Spoon-Knife") == "octocat"
    assert normalize_github_username("github.com/rudra-dev?tab=repositories") == "rudra-dev"
    assert normalize_github_username("https://github.com/features") == ""
    assert normalize_github_username("https://gitlab.com/someone") == ""


def test_inspect_github_node_degrades_gracefully_on_transient_llm_error() -> None:
    """Optional GitHub LLM failure degrades to partial report instead of crashing the panel."""
    fake_structured = MagicMock()
    fake_structured.invoke.side_effect = RuntimeError("429 RateLimitError")
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_structured

    with patch("src.nodes.github_node.get_llm", return_value=fake_llm), patch(
        "src.nodes.github_node.fetch_github_snapshot"
    ) as mock_fetch:
        mock_fetch.return_value.username = "realuser"
        mock_fetch.return_value.error = None
        mock_repo = MagicMock()
        mock_repo.name = "realuser/agent-eval"
        mock_fetch.return_value.repos = [mock_repo]

        result = inspect_github_node(
            {
                "github_username": "realuser",
                "parsed_resume": ParsedResume(candidate_name="Alex"),
            }
        )

    report = result["github_report"]
    assert isinstance(report, GitHubVerification)
    assert report.analyzed_repos == ["realuser/agent-eval"]
    assert "temporary LLM/rate-limit error" in report.inconsistencies[0]


def test_fetch_github_snapshot_handles_bad_json_and_nullable_counts() -> None:
    """Malformed JSON payloads fail cleanly and null counts coerce to zero without TypeError."""
    bad_json_transport = _make_mock_transport({"/users/badjson": (200, "<html>502</html>")})
    bad_snap = fetch_github_snapshot("badjson", transport=bad_json_transport)
    assert bad_snap.error is not None and "Network/API error" in bad_snap.error

    null_counts_transport = _make_mock_transport(
        {
            "/users/okuser": (200, {"name": "Ok User", "public_repos": None, "followers": None}),
            "/users/okuser/repos": (
                200,
                [
                    {
                        "name": "repo1",
                        "full_name": "okuser/repo1",
                        "fork": False,
                        "stargazers_count": None,
                        "pushed_at": None,
                        "topics": None,
                    }
                ],
            ),
            "/repos/okuser/repo1/readme": (429, "rate limited"),
        }
    )
    ok_snap = fetch_github_snapshot("okuser", transport=null_counts_transport)
    assert ok_snap.error is None
    assert ok_snap.public_repos == 0
    assert len(ok_snap.repos) == 1
    assert ok_snap.repos[0].stars == 0
    assert ok_snap.repos[0].readme_excerpt == ""
