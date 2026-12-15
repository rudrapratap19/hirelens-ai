"""Pydantic data contracts and LangGraph shared state definition.

Why define schemas before writing any agent/node logic?
1. Every LangGraph node receives and returns strongly typed data rather than
   fragile, unvalidated text blobs.
2. LLM calls use `.with_structured_output(Schema)` so the model API enforces
   these exact fields and types before the next node ever runs.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class ExperienceItem(BaseModel):
    """A single role or work-history entry extracted from a resume."""

    company: str = Field(description="Employer or organization name.")
    role: str = Field(description="Job title held by the candidate.")
    duration: str = Field(description="Date range or duration string as shown on resume.")
    bullets: list[str] = Field(
        default_factory=list,
        description="Individual responsibility or achievement bullet points.",
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Technologies, frameworks, or tools explicitly mentioned in this role.",
    )


class ParsedResume(BaseModel):
    """Factual, opinion-free representation of a candidate's resume."""

    candidate_name: str = Field(description="Candidate full name, or 'Unknown' if absent.")
    skills: list[str] = Field(
        default_factory=list,
        description="Deduplicated list of technical and domain skills stated on the resume.",
    )
    experience: list[ExperienceItem] = Field(
        default_factory=list,
        description="Chronological work experience entries.",
    )
    projects: list[str] = Field(
        default_factory=list,
        description="Notable personal, academic, or open-source project summaries.",
    )
    education: list[str] = Field(
        default_factory=list,
        description="Degrees, institutions, and graduation years.",
    )
    links: list[str] = Field(
        default_factory=list,
        description="URLs extracted from resume text or PDF annotations.",
    )
    detected_github_username: str | None = Field(
        default=None,
        description="GitHub handle if a valid github.com/<username> link was found.",
    )


class CriterionScore(BaseModel):
    """Assessment of one specific Job Description requirement."""

    requirement: str = Field(description="Specific requirement extracted from the JD.")
    category: Literal["must_have", "seniority", "nice_to_have", "domain"] = Field(
        description="Rubric bucket used for deterministic weighted scoring."
    )
    status: Literal["met", "partial", "missing"] = Field(
        description="Whether resume evidence fully meets, partially meets, or misses it."
    )
    evidence: str = Field(
        description="Exact supporting quote/fact from the resume, or 'None found'."
    )


class MatchEvaluation(BaseModel):
    """Complete JD rubric assessment with Python-calculated final score."""

    criteria: list[CriterionScore] = Field(
        default_factory=list,
        description="Per-requirement verdicts grounded in resume evidence.",
    )
    weighted_score_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Deterministic weighted score (0-100) computed in Python.",
    )
    summary: str = Field(
        default="",
        description="Concise 2-3 sentence summary of strengths and primary gaps.",
    )


class GitHubVerification(BaseModel):
    """Cross-verification findings from inspecting public GitHub repositories."""

    username: str = Field(description="Inspected GitHub username.")
    analyzed_repos: list[str] = Field(
        default_factory=list,
        description="Repository names inspected (e.g. 'owner/repo').",
    )
    verified_skills: list[str] = Field(
        default_factory=list,
        description="Resume skills backed by observable code/READMEs in public repos.",
    )
    undersold_projects: list[str] = Field(
        default_factory=list,
        description="Strong public repos/features that are missing or under-explained on the resume.",
    )
    inconsistencies: list[str] = Field(
        default_factory=list,
        description="Claims on the resume that lack supporting evidence or conflict with repos.",
    )


class HiringManagerCritique(BaseModel):
    """Skeptical review simulating a real technical hiring manager."""

    vague_bullets: list[str] = Field(
        default_factory=list,
        description="Bullets that state duties without explaining concrete scope or outcome.",
    )
    missing_metrics: list[str] = Field(
        default_factory=list,
        description="Claims that need quantified impact (latency, revenue, scale, users).",
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Buzzword stuffing, unclear ownership, timeline gaps, or stack mismatches.",
    )
    interview_questions: list[str] = Field(
        default_factory=list,
        description="Up to 5 tailored technical interview questions probing real gaps.",
    )


class BulletRewrite(BaseModel):
    """Single weak resume bullet rewritten into XYZ format without inventing facts."""

    original_bullet: str = Field(description="Original bullet text from the resume.")
    rewritten_xyz: str = Field(
        description=(
            "XYZ-format rewrite ('Accomplished [X] as measured by [Y], by doing [Z]'). "
            "Must use placeholders like [X%] or [N users] for any unstated metrics."
        )
    )
    missing_info_prompt: str = Field(
        description="Follow-up question asking the candidate for the real missing metric."
    )


class RewritePlan(BaseModel):
    """Wrapper model for structured LLM output of multiple bullet rewrites."""

    rewrites: list[BulletRewrite] = Field(
        default_factory=list,
        description="List of rewritten bullets with follow-up prompts.",
    )


class ReviewState(TypedDict, total=False):
    """Shared LangGraph state passed and updated across all graph nodes.

    Using `total=False` allows callers to invoke the graph with only the input
    keys (`raw_resume_text`, `extracted_links`, `job_description`, optional
    `github_username`), while each node returns a partial dict updating only
    the fields it owns.
    """

    # --- Inputs ---
    raw_resume_text: str
    extracted_links: list[str]
    job_description: str
    github_username: str | None

    # --- Structured Intermediate Outputs ---
    parsed_resume: ParsedResume | None
    match_report: MatchEvaluation | None
    github_report: GitHubVerification | None
    critique: HiringManagerCritique | None
    rewrites: list[BulletRewrite] | None

    # --- Guardrail & Control Flow State ---
    rewrite_attempts: int
    guardrail_passed: bool
    guardrail_feedback: str | None

    # --- Final Deliverable ---
    final_markdown: str | None
