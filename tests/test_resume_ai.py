"""Tests for the LLM layer (resume_ai.py) using the fake OpenAI client.

What we check:
  1. The right prompt, model and output schema are sent to the model.
  2. Guardrail rules (no fabrication) are always in the system prompt.
  3. Every failure mode becomes a clear error: refusal, empty output, cut-off output.
  4. Model listing keeps preferred models first and filters out non-chat models.
"""
from types import SimpleNamespace

import openai
import pytest
from pydantic import ValidationError

import resume_ai
from resume_ai import (
    RefusalError, TailorResult, Verification, list_chat_models, tailor_resume, verify_resume,
)

RESUME = "Jane Doe\nTest Manager at Acme Insurance\nSelenium, Python"
JOB = "We need a GenAI QA Lead with Python and LLM evaluation skills."


# ---------- tailor_resume ----------

def test_tailor_sends_resume_job_and_schema(fake_openai, sample_result):
    fake_openai.completions.parsed = sample_result

    result = tailor_resume(RESUME, JOB, api_key="sk-test", model="gpt-5-mini")

    assert result is sample_result
    call = fake_openai.completions.calls[0]
    assert call["model"] == "gpt-5-mini"
    assert call["response_format"] is TailorResult          # structured output schema
    system, user = call["messages"][0]["content"], call["messages"][1]["content"]
    assert f"<original_resume>\n{RESUME}\n</original_resume>" in user
    assert f"<job_description>\n{JOB}\n</job_description>" in user
    assert system == resume_ai.TAILOR_SYSTEM
    assert fake_openai.api_keys_seen == ["sk-test"]


@pytest.mark.parametrize("rule", [
    "Use ONLY facts present in the original resume",
    "Never invent",
    "missing_skills, never in the resume",
    "Keep contact details exactly",
])
def test_no_fabrication_rules_are_in_system_prompt(rule):
    # Guardrail regression test: if someone edits the prompt and drops a rule, this fails.
    assert rule in resume_ai.TAILOR_SYSTEM


def test_preferences_included_only_when_given(fake_openai, sample_result):
    fake_openai.completions.parsed = sample_result

    tailor_resume(RESUME, JOB, extra_instructions="  keep it to one page  ")
    tailor_resume(RESUME, JOB, extra_instructions="   ")

    with_prefs = fake_openai.completions.calls[0]["messages"][1]["content"]
    without_prefs = fake_openai.completions.calls[1]["messages"][1]["content"]
    assert "<candidate_preferences>\nkeep it to one page\n</candidate_preferences>" in with_prefs
    assert "<candidate_preferences>" not in without_prefs


def test_default_model_is_used(fake_openai, sample_result):
    fake_openai.completions.parsed = sample_result
    tailor_resume(RESUME, JOB)
    assert fake_openai.completions.calls[0]["model"] == resume_ai.DEFAULT_MODEL


# ---------- failure modes ----------

def test_refusal_raises_refusal_error(fake_openai):
    fake_openai.completions.refusal = "I can't help with that."
    with pytest.raises(RefusalError, match="declined"):
        tailor_resume(RESUME, JOB)


def test_empty_output_raises_clear_error(fake_openai):
    fake_openai.completions.parsed = None
    with pytest.raises(RuntimeError, match="no usable output"):
        tailor_resume(RESUME, JOB)


def test_cut_off_response_raises_clear_error(fake_openai):
    fake_openai.completions.error = openai.LengthFinishReasonError(
        completion=SimpleNamespace(usage=None))
    with pytest.raises(RuntimeError, match="cut off"):
        tailor_resume(RESUME, JOB)


# ---------- verify_resume (the fact-check pass) ----------

def test_verify_sends_original_and_tailored_json(fake_openai, sample_resume, unfaithful):
    fake_openai.completions.parsed = unfaithful

    v = verify_resume(RESUME, sample_resume)

    assert v.is_faithful is False
    assert v.flagged_claims[0].claim == "Kubernetes"
    call = fake_openai.completions.calls[0]
    assert call["response_format"] is Verification
    assert call["messages"][0]["content"] == resume_ai.VERIFY_SYSTEM
    user = call["messages"][1]["content"]
    assert f"<original_resume>\n{RESUME}\n</original_resume>" in user
    assert '"name": "Jane Doe"' in user                     # tailored resume sent as JSON
    assert "Led AI-driven test case generation." in user


# ---------- list_chat_models ----------

def test_list_models_prefers_best_and_filters_non_chat(monkeypatch):
    from conftest import FakeClient
    client = FakeClient(model_ids=[
        "gpt-4o-mini", "gpt-4.1-mini", "o3", "gpt-4o-audio-preview", "gpt-4o-realtime",
        "text-embedding-3-small", "dall-e-3", "gpt-4o-mini-tts", "omni-moderation-latest",
    ])
    monkeypatch.setattr(resume_ai, "_client", lambda key: client)

    models = list_chat_models("sk-test")

    assert models[:2] == ["gpt-4.1-mini", "gpt-4o-mini"]           # preferred order, best first
    assert "o3" in models
    for excluded in ["gpt-4o-audio-preview", "gpt-4o-realtime", "text-embedding-3-small",
                     "dall-e-3", "gpt-4o-mini-tts", "omni-moderation-latest"]:
        assert excluded not in models


# ---------- output schemas ----------

def test_schema_rejects_incomplete_model_output():
    # If the model ever returns JSON missing required fields, validation fails loudly.
    with pytest.raises(ValidationError):
        TailorResult.model_validate({"analysis": {"job_title": "X"}})


def test_schema_optional_sections_default_to_empty(sample_resume):
    minimal = sample_resume.model_copy(update={"projects": [], "certifications": []})
    data = minimal.model_dump()
    data.pop("projects"), data.pop("certifications"), data.pop("education")
    rebuilt = type(sample_resume).model_validate(data)
    assert rebuilt.projects == [] and rebuilt.education == [] and rebuilt.certifications == []


# ---------- verify-and-repair loop ----------

from resume_ai import RepairResult, repair_resume, verify_and_repair  # noqa: E402


def _without_kubernetes(resume):
    return resume.model_copy(update={"skills": [s for s in resume.skills if s != "Kubernetes"]})


def test_repair_sends_flags_and_restores_protected_fields(fake_openai, sample_resume, unfaithful):
    bad = sample_resume.model_copy(update={"name": "Dr. Jane Doe", "contact_line": "fake@evil.com"})
    fake_openai.completions.parsed = RepairResult(resume=bad, fixes=["Removed Kubernetes."])

    result = repair_resume(RESUME, sample_resume, unfaithful.flagged_claims, api_key="sk-test")

    call = fake_openai.completions.calls[0]
    assert call["messages"][0]["content"] == resume_ai.REPAIR_SYSTEM
    assert "<flagged_claims>\n- Kubernetes (reason: Not in original resume)" in call["messages"][1]["content"]
    assert call["response_format"] is RepairResult
    # The model tried to change the name and contact line; code put them back.
    assert result.resume.name == "Jane Doe"
    assert result.resume.contact_line == "jane@example.com | 555-0100"


def test_repair_prompt_forbids_new_claims():
    assert "Change ONLY the flagged claims" in resume_ai.REPAIR_SYSTEM
    assert "Never add new" in resume_ai.REPAIR_SYSTEM


def test_clean_resume_is_not_repaired(fake_openai, sample_resume, faithful):
    fake_openai.completions.parsed = faithful

    checked = verify_and_repair(RESUME, sample_resume, api_key="sk-test")

    assert len(fake_openai.completions.calls) == 1          # one fact-check, no repair
    assert checked.rounds == 0 and checked.resume == sample_resume


def test_flagged_resume_is_repaired_then_rechecked(fake_openai, sample_resume, unfaithful, faithful):
    planted = sample_resume.model_copy(update={"skills": sample_resume.skills + ["Kubernetes"]})
    fixed = _without_kubernetes(planted)
    fake_openai.completions.queue = [unfaithful, RepairResult(resume=fixed, fixes=["Removed Kubernetes."]), faithful]

    checked = verify_and_repair(RESUME, planted, api_key="sk-test")

    systems = [c["messages"][0]["content"] for c in fake_openai.completions.calls]
    assert systems == [resume_ai.VERIFY_SYSTEM, resume_ai.REPAIR_SYSTEM, resume_ai.VERIFY_SYSTEM]
    assert checked.rounds == 1
    assert "Kubernetes" not in checked.resume.skills
    assert checked.initial_flags[0].claim == "Kubernetes"      # history kept for the user
    assert checked.fixes == ["Removed Kubernetes."]
    assert checked.verification.flagged_claims == []


def test_loop_stops_after_max_rounds(fake_openai, sample_resume, unfaithful):
    repair = RepairResult(resume=sample_resume, fixes=["Tried."])
    fake_openai.completions.queue = [unfaithful, repair, unfaithful, repair, unfaithful]

    checked = verify_and_repair(RESUME, sample_resume, api_key="sk-test", max_rounds=2)

    assert len(fake_openai.completions.calls) == 5           # verify + 2 x (repair + verify)
    assert checked.rounds == 2
    assert checked.verification.flagged_claims                # still flagged: shown to the user


def test_invented_project_links_are_dropped(sample_resume):
    original = "Projects: Resume Tailor. GitHub: github.com/jane/resume-tailor"
    r = sample_resume.model_copy(update={"projects": [resume_ai.Project(
        name="Resume Tailor", description="App.",
        links=["GitHub: github.com/jane/resume-tailor", "Demo: jane-fake-demo.streamlit.app"])]})
    resume_ai.keep_real_links(r, original)
    assert r.projects[0].links == ["GitHub: github.com/jane/resume-tailor"]


def test_repair_cannot_drop_project_links(fake_openai, sample_resume, unfaithful):
    with_link = sample_resume.model_copy(update={"projects": [resume_ai.Project(
        name="Resume Tailor", description="App.", links=["GitHub: github.com/jane/rt"])]})
    lost = with_link.model_copy(update={"projects": [resume_ai.Project(name="Resume Tailor", description="App.")]})
    fake_openai.completions.parsed = RepairResult(resume=lost, fixes=["Removed Kubernetes."])
    result = repair_resume(RESUME, with_link, unfaithful.flagged_claims, api_key="sk-test")
    assert result.resume.projects[0].links == ["GitHub: github.com/jane/rt"]


def test_tailor_prompt_keeps_project_links():
    assert "projects[].links" in resume_ai.TAILOR_SYSTEM
