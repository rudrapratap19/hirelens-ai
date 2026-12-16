"""Node 3: Cross-verify resume claims against public GitHub repositories.

Key engineering principle:
- Work done at private companies will NOT appear on a candidate's public GitHub.
  So this verifier distinguishes between "verified in public code", "undersold
  public project worth highlighting on the resume", and "public claim mismatch"
  (e.g., a linked GitHub project claiming tech that isn't actually used there).
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from src.config import get_llm, invoke_structured, is_auth_or_client_error
from src.models import GitHubVerification, ReviewState
from src.tools.github_client import fetch_github_snapshot

_GITHUB_SYSTEM_PROMPT = """You are a technical engineer cross-verifying a candidate's resume against their public GitHub snapshot.
Be fair and evidence-driven:
- `analyzed_repos`: List the exact repository names you inspected.
- `verified_skills`: Skills from the resume clearly supported by repo languages, topics, or READMEs.
- `undersold_projects`: Public repos that demonstrate strong work (architecture, tests, docs, stars) that are missing or poorly explained on the resume.
- `inconsistencies`: Claims or public project descriptions on the resume that conflict with or lack evidence in the inspected public repos. Note clearly that private employer work is naturally absent from public GitHub."""


def inspect_github_node(state: ReviewState) -> dict[str, object]:
    """LangGraph node that inspects public GitHub repos and cross-verifies claims."""
    username = (state.get("github_username") or "").strip()
    if not username:
        return {"github_report": None}

    parsed_resume = state.get("parsed_resume")
    if parsed_resume is None:
        raise ValueError("`parsed_resume` is missing; `parse_resume` must run first.")

    snapshot = fetch_github_snapshot(username)

    if snapshot.error:
        return {
            "github_report": GitHubVerification(
                username=snapshot.username,
                inconsistencies=[f"GitHub verification skipped/failed: {snapshot.error}"],
            )
        }

    if not snapshot.repos:
        return {
            "github_report": GitHubVerification(
                username=snapshot.username,
                inconsistencies=[
                    "No non-fork public repositories found on this GitHub profile."
                ],
            )
        }

    try:
        verification: GitHubVerification = invoke_structured(
            get_llm(tier="fast"),
            GitHubVerification,
            [
                SystemMessage(content=_GITHUB_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Parsed Resume (JSON):\n{parsed_resume.model_dump_json(indent=2)}\n\n"
                        f"GitHub Public Snapshot (JSON):\n{snapshot.model_dump_json(indent=2)}"
                    )
                ),
            ],
        )
    except Exception as exc:
        detail = str(exc).lower()
        if (
            is_auth_or_client_error(exc)
            or (isinstance(exc, ValueError) and ("is missing" in detail or "unsupported llm_provider" in detail))
        ) and not isinstance(exc, ValidationError):
            raise
        return {
            "github_report": GitHubVerification(
                username=snapshot.username,
                analyzed_repos=[repo.name for repo in snapshot.repos],
                inconsistencies=[
                    (
                        "GitHub AI cross-check could not finish due to a temporary LLM/rate-limit "
                        "error; core JD review and bullet rewrites completed."
                    )
                ],
            )
        }

    # Deterministically keep exact analyzed repo names & username from the API snapshot.
    verification = verification.model_copy(
        update={
            "username": snapshot.username,
            "analyzed_repos": [repo.name for repo in snapshot.repos],
        }
    )

    return {"github_report": verification}
