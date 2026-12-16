"""Bounded GitHub REST API client for cross-verifying resume claims.

Why keep GitHub fetching in a separate Python module with strict caps?
1. Context budget: Fetching entire source trees would blow past LLM token limits.
   Instead, we fetch only profile metadata, non-fork repo stats, and truncated
   READMEs for the top `MAX_REPOS_TO_INSPECT` repositories.
2. Fault tolerance: Network errors, 404 usernames, empty profiles, or rate limits
   return a structured `error` field instead of crashing the LangGraph pipeline.
"""

from __future__ import annotations

import os
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field

from src.config import MAX_README_CHARS, MAX_REPOS_TO_INSPECT

_GITHUB_API_BASE = "https://api.github.com"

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

_GITHUB_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)(?:[/?#].*)?$",
    re.IGNORECASE,
)


def normalize_github_username(raw: str) -> str:
    """Normalize `@handle`, full GitHub URLs, or plain handles into a username.

    Returns an empty string for empty inputs or reserved non-user GitHub paths
    such as `https://github.com/features`.
    """
    cleaned = raw.strip().lstrip("@").rstrip("/")
    if not cleaned:
        return ""

    match = _GITHUB_URL_RE.match(cleaned)
    if match:
        candidate = match.group(1)
        return "" if candidate.lower() in _GITHUB_RESERVED_PATHS else candidate

    # If user pasted an unknown non-GitHub URL, reject cleanly instead of 404ing
    if "://" in cleaned or "/" in cleaned:
        return ""
    return "" if cleaned.lower() in _GITHUB_RESERVED_PATHS else cleaned


class GitHubRepoSummary(BaseModel):
    """Condensed metadata and README excerpt for one public repository."""

    name: str
    description: str | None = None
    language: str | None = None
    stars: int = 0
    updated_at: str = ""
    topics: list[str] = Field(default_factory=list)
    readme_excerpt: str = ""


class GitHubProfileSnapshot(BaseModel):
    """Bounded snapshot of a candidate's public GitHub activity."""

    username: str
    name: str | None = None
    bio: str | None = None
    public_repos: int = 0
    followers: int = 0
    repos: list[GitHubRepoSummary] = Field(default_factory=list)
    error: str | None = None


def _build_headers(token: str | None, accept: str = "application/vnd.github+json") -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "hirelens-ai/0.1",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _truncate_readme(text: str, max_chars: int = MAX_README_CHARS) -> str:
    """Collapse excessive whitespace and truncate README text to fit token budgets."""
    cleaned = "\n".join(line.rstrip() for line in text.strip().splitlines())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "\n...[truncated]"


def _fetch_readme_excerpt(
    client: httpx.Client,
    full_name: str,
    token: str | None,
) -> tuple[str, bool]:
    """Fetch raw README markdown for a repo, flagging rate limits separately."""
    response = client.get(
        f"{_GITHUB_API_BASE}/repos/{full_name}/readme",
        headers=_build_headers(token, accept="application/vnd.github.raw+json"),
    )
    if response.status_code == 200:
        return _truncate_readme(response.text), False
    if response.status_code in (403, 429):
        return "", True
    return "", False


def fetch_github_snapshot(
    username: str,
    token: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> GitHubProfileSnapshot:
    """Fetch a candidate's GitHub profile and top non-fork repositories.

    Args:
        username: GitHub handle or profile URL (e.g., `'octocat'` or `'https://github.com/octocat'`).
        token: Optional GitHub Personal Access Token. Defaults to `GITHUB_TOKEN`
            from `.env` when present.
        transport: Optional `httpx.BaseTransport` (used in tests for mocking HTTP).
    """
    clean_user = normalize_github_username(username)
    if not clean_user:
        return GitHubProfileSnapshot(username=username, error="Invalid or empty GitHub username.")

    resolved_token = (
        token if token is not None else (os.getenv("GITHUB_TOKEN") or "").strip() or None
    )

    client_kwargs: dict[str, Any] = {"timeout": 10.0}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:
            user_resp = client.get(
                f"{_GITHUB_API_BASE}/users/{clean_user}",
                headers=_build_headers(resolved_token),
            )
            if user_resp.status_code == 404:
                return GitHubProfileSnapshot(
                    username=clean_user,
                    error=f"GitHub user '{clean_user}' not found (404).",
                )
            if user_resp.status_code in (403, 429):
                return GitHubProfileSnapshot(
                    username=clean_user,
                    error=(
                        "GitHub API rate limit reached (HTTP "
                        f"{user_resp.status_code}). Add a read-only GITHUB_TOKEN in .env "
                        "to raise the limit from 60 to 5,000 requests/hour."
                    ),
                )
            user_resp.raise_for_status()
            user_data = user_resp.json()

            repos_resp = client.get(
                f"{_GITHUB_API_BASE}/users/{clean_user}/repos",
                params={"sort": "pushed", "per_page": 30, "type": "owner"},
                headers=_build_headers(resolved_token),
            )
            if repos_resp.status_code in (403, 429):
                return GitHubProfileSnapshot(
                    username=clean_user,
                    error="GitHub API rate limit reached while listing repositories.",
                )
            repos_resp.raise_for_status()
            raw_repos = repos_resp.json()
            if not isinstance(raw_repos, list):
                return GitHubProfileSnapshot(
                    username=clean_user,
                    error="Unexpected response format from GitHub repositories API.",
                )

            # Exclude forks so we evaluate the candidate's own code and READMEs.
            original_repos = [
                repo for repo in raw_repos if isinstance(repo, dict) and not repo.get("fork", False)
            ]
            original_repos.sort(
                key=lambda r: (int(r.get("stargazers_count") or 0), r.get("pushed_at") or ""),
                reverse=True,
            )
            top_repos = original_repos[:MAX_REPOS_TO_INSPECT]

            summaries: list[GitHubRepoSummary] = []
            readme_rate_limited = False
            for repo in top_repos:
                full_name = repo.get("full_name") or f"{clean_user}/{repo.get('name', '')}"
                readme_excerpt = ""
                if not readme_rate_limited:
                    readme_excerpt, readme_rate_limited = _fetch_readme_excerpt(
                        client, full_name, resolved_token
                    )
                summaries.append(
                    GitHubRepoSummary(
                        name=full_name,
                        description=repo.get("description"),
                        language=repo.get("language"),
                        stars=int(repo.get("stargazers_count") or 0),
                        updated_at=repo.get("pushed_at") or "",
                        topics=list(repo.get("topics") or []),
                        readme_excerpt=readme_excerpt,
                    )
                )

            return GitHubProfileSnapshot(
                username=clean_user,
                name=user_data.get("name") if isinstance(user_data, dict) else None,
                bio=user_data.get("bio") if isinstance(user_data, dict) else None,
                public_repos=int((user_data.get("public_repos") or 0) if isinstance(user_data, dict) else 0),
                followers=int((user_data.get("followers") or 0) if isinstance(user_data, dict) else 0),
                repos=summaries,
            )
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        return GitHubProfileSnapshot(
            username=clean_user,
            error=f"Network/API error querying GitHub: {exc}",
        )
