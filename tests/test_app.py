"""End-to-end UI tests for app.py using Streamlit's AppTest (runs the real app headless).

Covers:
  - Security: a server-side OPENAI_API_KEY is ignored unless USE_ENV_KEY=1,
    so visitors to the public app can never spend the owner's credits.
  - Input validation messages.
  - The happy path: tailor + fact-check results are rendered (LLM calls are faked).
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import export
import resume_ai

APP = str(Path(__file__).resolve().parents[1] / "app.py")
LONG_RESUME = "Jane Doe - Test Manager at Acme Insurance. " * 5
LONG_JOB = "GenAI QA Lead needing Python, LLM evaluation and test automation. " * 3


def run_app(monkeypatch, *, server_key="", use_env_key="0", models=("gpt-4.1-mini",)):
    # Set env vars BEFORE the app loads; load_dotenv() never overrides existing values,
    # so a developer's local .env cannot leak into these tests.
    monkeypatch.setenv("OPENAI_API_KEY", server_key)
    monkeypatch.setenv("USE_ENV_KEY", use_env_key)
    monkeypatch.setattr(resume_ai, "list_chat_models", lambda key: list(models))
    # Fake PDF converter: the real one starts Word / LibreOffice (slow locally, absent in CI).
    monkeypatch.setattr(export, "pdf_available", lambda: True)
    monkeypatch.setattr(export, "to_pdf", lambda docx_bytes: b"%PDF-1.7 fake")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def key_status(at) -> str:
    return " ".join(m.value for m in at.sidebar.markdown)


def test_server_key_is_ignored_on_public_deployment(monkeypatch):
    at = run_app(monkeypatch, server_key="sk-owner-secret", use_env_key="0")
    assert "not set" in key_status(at)


def test_server_key_used_only_when_explicitly_enabled(monkeypatch):
    at = run_app(monkeypatch, server_key="sk-owner-secret", use_env_key="1")
    assert "found" in key_status(at)


def test_visitor_key_in_sidebar_is_accepted(monkeypatch):
    at = run_app(monkeypatch)
    at.sidebar.text_input[0].input("sk-visitor-key").run()
    assert "found" in key_status(at)


def test_tailor_without_key_shows_error(monkeypatch):
    at = run_app(monkeypatch)
    at.button[0].click().run()
    assert "Add your OpenAI API key" in at.error[0].value


@pytest.mark.parametrize("resume, job, message", [
    ("too short", LONG_JOB, "Please provide your resume"),
    (LONG_RESUME, "too short", "Please paste the full job description"),
])
def test_short_inputs_are_rejected(monkeypatch, resume, job, message):
    at = run_app(monkeypatch)
    at.sidebar.text_input[0].input("sk-visitor-key")
    at.text_area[0].input(resume)
    at.text_area[1].input(job)
    at.button[0].click().run()
    assert message in at.error[0].value


def _tailor_with_fakes(monkeypatch, result, verifications, repaired=None, auto_fix=True, pdf=True):
    """Run the app with fake model calls. `verifications` are returned in order, one per fact-check."""
    calls = {"verify": 0, "repair": 0}
    verifications = verifications if isinstance(verifications, list) else [verifications]

    def fake_tailor(resume_text, job_text, extra, api_key=None, model=None):
        calls["tailor"] = dict(api_key=api_key, model=model)
        return result

    def fake_verify(*a, **k):
        calls["verify"] += 1
        return verifications[min(calls["verify"], len(verifications)) - 1]

    def fake_repair(resume_text, tailored, flagged, api_key=None, model=None):
        calls["repair"] += 1
        return resume_ai.RepairResult(resume=repaired or tailored, fixes=["Removed Kubernetes from skills."])

    monkeypatch.setattr(resume_ai, "tailor_resume", fake_tailor)
    monkeypatch.setattr(resume_ai, "verify_resume", fake_verify)
    monkeypatch.setattr(resume_ai, "repair_resume", fake_repair)
    at = run_app(monkeypatch)
    if not pdf:
        monkeypatch.setattr(export, "pdf_available", lambda: False)
    at.sidebar.text_input[0].input("sk-visitor-key")
    if not auto_fix:
        at.sidebar.checkbox[1].uncheck()
    at.text_area[0].input(LONG_RESUME)
    at.text_area[1].input(LONG_JOB)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at, calls


def test_happy_path_shows_results_and_passed_fact_check(monkeypatch, sample_result, faithful):
    at, calls = _tailor_with_fakes(monkeypatch, sample_result, faithful)

    assert calls["tailor"] == {"api_key": "sk-visitor-key", "model": "gpt-4.1-mini"}
    assert "72/100" in [m.value for m in at.metric]
    assert any("Fact-check passed" in s.value for s in at.success)
    assert any("# Jane Doe" in m.value for m in at.markdown)


def test_flagged_claim_is_auto_fixed_and_shown(monkeypatch, sample_result, unfaithful, faithful):
    planted = sample_result.resume.model_copy(update={"skills": ["Selenium", "Kubernetes"]})
    result = sample_result.model_copy(update={"resume": planted})
    fixed = planted.model_copy(update={"skills": ["Selenium"]})

    at, calls = _tailor_with_fakes(monkeypatch, result, [unfaithful, faithful], repaired=fixed)

    assert calls["repair"] == 1 and calls["verify"] == 2
    assert any("Auto-fixed 1 claim" in e.label for e in at.expander)
    assert any("passed after auto-fix" in s.value for s in at.success)
    resume_md = next(m.value for m in at.markdown if m.value.startswith("# Jane Doe"))
    assert "Kubernetes" not in resume_md                    # the shown/downloaded resume is the fixed one


def test_flags_are_only_warned_when_auto_fix_is_off(monkeypatch, sample_result, unfaithful):
    at, calls = _tailor_with_fakes(monkeypatch, sample_result, unfaithful, auto_fix=False)

    assert calls["repair"] == 0
    assert any("Fact-check flagged" in w.value for w in at.warning)
    assert any("Kubernetes" in m.value for m in at.markdown)


def test_claims_still_flagged_after_repair_are_warned(monkeypatch, sample_result, unfaithful):
    at, calls = _tailor_with_fakes(monkeypatch, sample_result, unfaithful)   # never becomes clean

    assert calls["repair"] == 2                                              # max_rounds, then stop
    assert any("Fact-check flagged" in w.value for w in at.warning)


# ---------- public-deployment hardening ----------

@pytest.mark.parametrize("field, message", [
    ("resume", "Your resume is too long"),
    ("job", "The job description is too long"),
])
def test_oversized_inputs_are_rejected_before_any_api_call(monkeypatch, field, message):
    monkeypatch.setattr(resume_ai, "tailor_resume", lambda *a, **k: pytest.fail("API must not be called"))
    huge = "Experienced test manager. " * 1000                       # 26,000 characters
    at = run_app(monkeypatch)
    at.sidebar.text_input[0].input("sk-visitor-key")
    at.text_area[0].input(huge if field == "resume" else LONG_RESUME)
    at.text_area[1].input(huge if field == "job" else LONG_JOB)
    at.button[0].click().run()
    assert message in at.error[0].value


def test_privacy_note_is_shown(monkeypatch):
    at = run_app(monkeypatch)
    assert any("does not save your files" in i.value for i in at.info)


def test_upload_limit_and_pinned_dependencies():
    import tomllib
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["maxUploadSize"] <= 10
    reqs = [l for l in (root / "requirements.txt").read_text().splitlines() if l and not l.startswith("#")]
    assert reqs and all("==" in r for r in reqs), "every runtime dependency must be pinned"
    assert not (root / ".streamlit" / "secrets.toml").exists() or ".streamlit/secrets.toml" in \
        (root / ".gitignore").read_text()


def _download_labels(at):
    return [el.proto.label for el in at.get("download_button")]


def test_results_offer_docx_pdf_and_markdown_downloads(monkeypatch, sample_result, faithful):
    at, _ = _tailor_with_fakes(monkeypatch, sample_result, faithful)
    labels = _download_labels(at)
    assert any("DOCX" in l for l in labels) and any("PDF" in l for l in labels) and any("Markdown" in l for l in labels)


def test_pdf_button_is_replaced_by_a_note_without_a_converter(monkeypatch, sample_result, faithful):
    at, _ = _tailor_with_fakes(monkeypatch, sample_result, faithful, pdf=False)
    assert not any("PDF" in l for l in _download_labels(at))
    assert any("PDF download needs LibreOffice or Microsoft Word" in c.value for c in at.caption)
