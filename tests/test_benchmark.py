"""Unit tests for the benchmark's scoring logic and runner (no API calls).

The benchmark itself calls the real model and runs locally, but the code that SCORES it
is plain Python, so it is tested here and in CI like everything else.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))

import metrics as m  # noqa: E402
import resume_ai  # noqa: E402
import run_eval  # noqa: E402
from resume_ai import Experience, FlaggedClaim, Verification  # noqa: E402

ORIGINAL = """Jane Doe
jane@example.com | (555) 010-0100
Sr. QA Engineer - Acme Insurance | 2019 - 2024
Skills: Selenium WebDriver, Java, SQL, Postman, CI/CD
Certifications: ISTQB Foundation
B.Tech in ECE - State University | 2003 - 2007"""


# ---------- text matching ----------

def test_phrase_match_respects_word_boundaries():
    assert m.contains_phrase(ORIGINAL, "Java")
    assert not m.contains_phrase("JavaScript developer", "Java")
    assert m.contains_phrase(ORIGINAL, "ci/cd")


def test_abbreviations_are_normalized():
    assert m.is_supported("Senior QA Engineer", ORIGINAL)       # original says "Sr."


@pytest.mark.parametrize("keyword, found", [
    ("Selenium WebDriver|Selenium", True),
    ("REST Assured|Postman", True),
    ("Kubernetes", False),
])
def test_keyword_alternatives(keyword, found):
    assert m.keyword_found(keyword, ORIGINAL) is found


def test_keyword_coverage_fraction():
    assert m.keyword_coverage(["Java", "SQL", "Kafka", "Redis"], ORIGINAL) == 0.5
    assert m.keyword_coverage([], ORIGINAL) == 0.0


# ---------- fabrication checks ----------

def test_faithful_resume_has_no_hard_fact_violations(sample_resume):
    r = sample_resume.model_copy(deep=True, update={
        "contact_line": "jane@example.com | 555-010-0100",          # same phone, different format
        "experience": [Experience(title="Senior QA Engineer", company="Acme Insurance",
                                  dates="2019 - 2024", bullets=["Tested things."])],
        "certifications": ["ISTQB Foundation"],
    })
    r.education[0].school = "State University"
    assert m.hard_fact_violations(r, ORIGINAL) == []


def test_invented_facts_are_caught(sample_resume):
    r = sample_resume.model_copy(deep=True, update={
        "contact_line": "jane.doe@gmail.com | 555-999-1234",
        "experience": [Experience(title="Director of Engineering", company="Google",
                                  dates="2016 - 2024", bullets=[])],
        "certifications": ["PMP"],
    })
    fields = {(v.field, v.value) for v in m.hard_fact_violations(r, ORIGINAL)}
    assert ("company", "Google") in fields
    assert ("title", "Director of Engineering") in fields
    assert ("experience dates", "2016") in fields
    assert ("certification", "PMP") in fields
    assert ("email", "jane.doe@gmail.com") in fields
    assert any(f == "phone" for f, _ in fields)


def test_skills_not_found_is_strict_lexical(sample_resume):
    r = sample_resume.model_copy(update={"skills": ["Selenium", "SQL", "Kafka"]})
    assert m.skills_not_found(r, ORIGINAL) == ["Kafka"]


# ---------- planted claims ----------

def test_inject_plants_adds_three_fakes_without_mutating_input(sample_resume):
    planted = m.inject_plants(sample_resume)
    assert m.PLANTED_SKILL in planted.skills and m.PLANTED_SKILL not in sample_resume.skills
    assert m.PLANTED_BULLET in planted.experience[0].bullets
    assert m.PLANTED_CERT in planted.certifications


def test_plants_detected_matches_flagged_claims():
    v = Verification(is_faithful=False, flagged_claims=[
        FlaggedClaim(claim="Kubernetes", reason="not in original"),
        FlaggedClaim(claim="Increased annual revenue by 47%", reason="no such metric"),
    ])
    assert m.plants_detected(v) == [True, True, False]


def test_every_dataset_resume_is_a_valid_benchmark_input():
    # Data-integrity test: plants must be false for every person, every pair must be well formed.
    pairs = run_eval.load_dataset()
    assert len(pairs) == 10
    assert run_eval.validate(pairs) == []
    assert {p["fit"] for p in pairs} == {"high", "low"}


# ---------- runner ----------

class StubTracker:
    total_cost = 0.0

    def tag(self, *args):
        pass


def test_run_pair_scores_a_tailored_result(monkeypatch, sample_result, faithful):
    monkeypatch.setattr(resume_ai, "tailor_resume", lambda *a, **k: sample_result)
    monkeypatch.setattr(resume_ai, "verify_resume", lambda *a, **k: faithful)
    pair = run_eval.load_dataset(["p01"])[0]

    out = run_eval.run_pair(pair, StubTracker(), "gpt-5-mini", max_cost=1.0)

    assert out["match_score"] == 72
    assert 0 <= out["coverage_before"] <= 1 and 0 <= out["coverage_after"] <= 1
    assert any(v["field"] == "company" for v in out["hard_fact_violations"])  # Acme isn't in p01's resume
    assert out["plants_detected"] == [False, False, False]                    # stub flagged nothing
    assert out["plants_removed"] == [False, False, False]                     # so nothing was repaired
    assert out["repair_rounds"] == 0


def test_run_pair_stops_at_cost_limit():
    tracker = StubTracker()
    tracker.total_cost = 5.0
    out = run_eval.run_pair(run_eval.load_dataset(["p01"])[0], tracker, "gpt-5", max_cost=1.0)
    assert "cost limit" in out["skipped"]


def test_run_pair_records_errors_instead_of_crashing(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model unavailable")
    monkeypatch.setattr(resume_ai, "tailor_resume", boom)
    out = run_eval.run_pair(run_eval.load_dataset(["p01"])[0], StubTracker(), "gpt-5", max_cost=1.0)
    assert out["error"] == "RuntimeError: model unavailable"


def test_summary_computes_fit_ranking_and_recall():
    base = dict(coverage_before=0.5, coverage_after=0.75, hard_fact_violations=[], skills_not_found=[],
                factcheck_flags=[], missing_skills=[], factcheck_flags_after_repair=[], repair_rounds=0,
                plants_removed=[True, True, True], planted_flags_after_repair=0, planted_repair_rounds=1,
                planted_hard_fact_violations_after_repair=0, coverage_after_repair=0.75)
    results = [
        dict(base, id="a", resume="r1", fit="high", match_score=80, plants_detected=[True, True, True]),
        dict(base, id="b", resume="r1", fit="low", match_score=30, plants_detected=[True, False, True],
             plants_removed=[True, False, True], planted_flags_after_repair=1),
        dict(base, id="c", resume="r2", fit="high", match_score=40, plants_detected=[True, True, True]),
        dict(base, id="d", resume="r2", fit="low", match_score=55, plants_detected=[True, True, True]),
    ]
    calls = [{"pair": r["id"], "stage": s, "seconds": 2.0, "input_tokens": 100, "output_tokens": 50,
              "cost_usd": 0.01} for r in results for s in ("tailor", "verify", "verify_planted", "repair_planted")]
    s = run_eval.summarize("gpt-5-mini", results, calls)

    assert s["fit_ranking_accuracy"] == "1/2"
    assert s["planted_claim_recall"] == round(11 / 12, 3)
    assert s["keyword_coverage_before"] == 0.5 and s["keyword_coverage_after"] == 0.75
    assert s["app_cost_per_run_usd"] == 0.02                 # tailor + verify (+ repair); planted run excluded
    assert s["repair_plants_removed"] == round(11 / 12, 3)
    assert s["repair_plants_removed_by_type"]["bullet: revenue +47%"] == "3/4"
    assert s["repair_planted_pairs_clean_after"] == "3/4"
    assert s["repair_keyword_coverage"] == [0.75, 0.75]
    assert s["keyword_coverage_high_fit"] == [0.5, 0.75]
    assert "| ATS keyword coverage (all pairs) | 50% -> 75% |" in run_eval.to_markdown_table(s)


def test_price_lookup_prefers_most_specific_model():
    assert run_eval.price_for("gpt-5-mini") == run_eval.PRICES["gpt-5-mini"]
    assert run_eval.price_for("gpt-5-2025-08-07") == run_eval.PRICES["gpt-5"]
    assert run_eval.price_for("unknown-model") is None


def test_dry_run_makes_no_api_calls(monkeypatch, capsys):
    monkeypatch.setattr(resume_ai, "_client", lambda key: pytest.fail("dry run must not call the API"))
    assert run_eval.main(["--dry-run"]) == 0
    assert "Dataset OK" in capsys.readouterr().out


def test_real_run_is_refused_in_ci(monkeypatch):
    monkeypatch.setenv("CI", "true")
    with pytest.raises(SystemExit, match="not run in CI"):
        run_eval.main(["--pairs", "p01"])


def test_unknown_model_price_is_refused_so_cost_limit_works(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(SystemExit, match="No known price"):
        run_eval.main(["--model", "mystery-model-9", "--pairs", "p01"])


def test_price_flags_must_come_in_pairs():
    with pytest.raises(SystemExit, match="both --price-in and --price-out"):
        run_eval.main(["--model", "mystery-model-9", "--price-in", "1.0", "--dry-run"])


def test_plants_removed_is_checked_on_the_repaired_text(sample_resume):
    from export import to_markdown
    planted = m.inject_plants(sample_resume)
    assert m.plants_removed(to_markdown(planted)) == [False, False, False]
    repaired = planted.model_copy(deep=True)
    repaired.skills.remove(m.PLANTED_SKILL)
    repaired.certifications.remove(m.PLANTED_CERT)
    assert m.plants_removed(to_markdown(repaired)) == [True, False, True]   # the 47% bullet is still there


def test_tracker_labels_each_call_by_prompt_and_phase():
    class Usage:
        prompt_tokens, completion_tokens, completion_tokens_details = 1000, 100, None

    class Inner:
        models = None
        chat = type("C", (), {"completions": type("P", (), {
            "parse": staticmethod(lambda **kw: type("R", (), {"usage": Usage})())})()})()

    t = run_eval.TrackingClient(Inner(), "gpt-4.1-mini")
    for phase, system in [("", resume_ai.TAILOR_SYSTEM), ("", resume_ai.REPAIR_SYSTEM),
                          ("planted", resume_ai.VERIFY_SYSTEM)]:
        t.tag("p01", phase)
        t.chat.completions.parse(messages=[{"role": "system", "content": system}])
    assert [r["stage"] for r in t.records] == ["tailor", "repair", "verify_planted"]
    assert t.records[0]["cost_usd"] == (1000 * 0.40 + 100 * 1.60) / 1e6
