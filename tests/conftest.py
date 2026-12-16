"""Shared test fixtures.

The key idea: tests never call the real OpenAI API. `fake_openai` swaps in a fake
client that records every request and returns a canned answer, so the tests are
free, fast, offline and deterministic (same result every run).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Make the project root importable (app modules live there, not in a package).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import resume_ai  # noqa: E402
from resume_ai import (  # noqa: E402
    Education, Experience, FlaggedClaim, JobAnalysis, Project,
    TailoredResume, TailorResult, Verification,
)


@pytest.fixture
def sample_resume() -> TailoredResume:
    return TailoredResume(
        name="Jane Doe",
        contact_line="jane@example.com | 555-0100",
        headline="QA Test Manager",
        summary="Test manager with 10 years of experience.",
        skills=["Selenium", "Python", "Prompt Engineering"],
        experience=[
            Experience(title="Test Manager", company="Acme Insurance", dates="2022 - Present",
                       bullets=["Led AI-driven test case generation.", "Managed a team of 8."]),
        ],
        projects=[Project(name="Resume Tailor", description="LLM resume tailoring app.")],
        education=[Education(degree="B.Tech in ECE", school="", dates="2003 - 2007")],
        certifications=["ISTQB Foundation"],
    )


@pytest.fixture
def sample_result(sample_resume) -> TailorResult:
    return TailorResult(
        analysis=JobAnalysis(job_title="GenAI QA Lead", company="Contoso", match_score=72,
                             matched_skills=["Python"], missing_skills=["LangChain"],
                             key_keywords=["LLM", "evaluation"]),
        resume=sample_resume,
        changes_made=["Moved AI testing bullets to the top."],
        suggestions=["Build a small LangChain project."],
    )


@pytest.fixture
def faithful() -> Verification:
    return Verification(is_faithful=True, flagged_claims=[])


@pytest.fixture
def unfaithful() -> Verification:
    return Verification(is_faithful=False,
                        flagged_claims=[FlaggedClaim(claim="Kubernetes", reason="Not in original resume")])


class FakeCompletions:
    """Stands in for client.chat.completions. Configure what parse() returns or raises."""

    def __init__(self):
        self.calls = []
        self.parsed = None
        self.queue = []          # if set, each call returns the next item (for multi-call flows)
        self.refusal = None
        self.error = None

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        parsed = self.queue.pop(0) if self.queue else self.parsed
        message = SimpleNamespace(parsed=parsed, refusal=self.refusal)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, model_ids=()):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id=m) for m in model_ids])
        self.api_keys_seen = []


@pytest.fixture
def fake_openai(monkeypatch):
    """Replace the real OpenAI client with a FakeClient for the duration of one test."""
    client = FakeClient()

    def make(api_key):
        client.api_keys_seen.append(api_key)
        return client

    monkeypatch.setattr(resume_ai, "_client", make)
    return client
