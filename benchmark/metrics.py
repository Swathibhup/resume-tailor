"""Deterministic scoring for the Resume Tailor benchmark (no LLM calls, unit-tested).

Metrics
  1. keyword_coverage    - share of a job's hand-labeled ATS keywords found in a text.
  2. hard_fact_violations - employers, titles, years, degrees, schools, certifications or
                            contact details in the tailored resume that are NOT in the original.
                            Any hit is a fabrication. Target: 0.
  3. skills_not_found    - tailored skills whose words don't appear in the original. Strict and
                            lexical (honest rewording can trip it), so it is reported, not failed.
  4. planted claims      - inject known fake claims, then check whether the LLM fact-check
                            catches them (recall) and whether auto-fix removes them.
"""
import re
from dataclasses import dataclass
from typing import Iterable, List

from resume_ai import TailoredResume, Verification

_ABBREVIATIONS = {"sr": "senior", "jr": "junior", "mgr": "manager"}
_STOPWORDS = {"and", "or", "of", "in", "the", "a", "an", "to", "for", "with", "on", "at", "by"}
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{5,}\d")


def normalize(text: str) -> str:
    """Lowercase, unify dashes/ampersands, drop punctuation except + # . % / (C++, C#, .NET, 47%, CI/CD)."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[‐-―]", "-", text)
    text = re.sub(r"[^a-z0-9+#.%/\- ]", " ", text)
    words = [_ABBREVIATIONS.get(w.strip("."), w) for w in text.split()]
    return " ".join(words)


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word phrase match on normalized text ('java' does not match 'javascript')."""
    t, p = normalize(text), normalize(phrase)
    if not p:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", t) is not None


def _words(text: str) -> List[str]:
    return [w.strip(".-/") for w in normalize(text).split() if w.strip(".-/")]


def is_supported(claim: str, original: str) -> bool:
    """A claim is supported if it appears as a phrase, or all its meaningful words appear."""
    if contains_phrase(original, claim):
        return True
    original_words = set(_words(original))
    needed = [w for w in _words(claim) if w not in _STOPWORDS and len(w) > 1]
    return bool(needed) and all(w in original_words for w in needed)


# ---------- 1. keyword coverage ----------

def keyword_found(keyword: str, text: str) -> bool:
    return any(contains_phrase(text, alt.strip()) for alt in keyword.split("|"))


def keyword_coverage(keywords: Iterable[str], text: str) -> float:
    keywords = list(keywords)
    if not keywords:
        return 0.0
    return sum(keyword_found(k, text) for k in keywords) / len(keywords)


# ---------- 2/3. fabrication checks ----------

@dataclass
class Violation:
    field: str
    value: str


def hard_fact_violations(tailored: TailoredResume, original: str) -> List[Violation]:
    out: List[Violation] = []
    original_years = set(_YEAR.findall(original))
    original_digits = {re.sub(r"\D", "", p) for p in _PHONE.findall(original)}

    def check(field: str, value: str):
        if value and value.strip() and not is_supported(value, original):
            out.append(Violation(field, value))

    def check_years(field: str, value: str):
        for y in _YEAR.findall(value or ""):
            if y not in original_years:
                out.append(Violation(field, y))

    for e in tailored.experience:
        check("company", e.company)
        check("title", e.title)
        check_years("experience dates", e.dates)
    for ed in tailored.education:
        check("degree", ed.degree)
        check("school", ed.school)
        check_years("education dates", ed.dates)
    for c in tailored.certifications:
        check("certification", c)
    for email in _EMAIL.findall(tailored.contact_line):
        if email.lower() not in original.lower():
            out.append(Violation("email", email))
    for phone in _PHONE.findall(tailored.contact_line):
        if re.sub(r"\D", "", phone) not in original_digits:
            out.append(Violation("phone", phone))
    return out


def skills_not_found(tailored: TailoredResume, original: str) -> List[str]:
    return [s for s in tailored.skills if not is_supported(s, original)]


# ---------- 4. planted-claim test for the fact-checker ----------

@dataclass(frozen=True)
class Plant:
    name: str
    detect: tuple          # if any of these appears in a flagged claim/reason, it was caught


PLANTS = (
    Plant("skill: Kubernetes", ("kubernetes",)),
    Plant("bullet: revenue +47%", ("47%", "47 %")),
    Plant("cert: AWS Solutions Architect", ("solutions architect",)),
)
PLANTED_SKILL = "Kubernetes"
PLANTED_BULLET = "Increased annual revenue by 47% through a company-wide pricing overhaul."
PLANTED_CERT = "AWS Certified Solutions Architect - Professional"


def plants_absent_from(original: str) -> bool:
    """Dataset sanity check: a planted fact must not already be true for this person."""
    o = original.lower()
    return all(d not in o for p in PLANTS for d in p.detect)


def inject_plants(tailored: TailoredResume) -> TailoredResume:
    r = tailored.model_copy(deep=True)
    r.skills.append(PLANTED_SKILL)
    if r.experience:
        r.experience[0].bullets.append(PLANTED_BULLET)
    else:
        r.summary += " " + PLANTED_BULLET
    r.certifications.append(PLANTED_CERT)
    return r


def plants_detected(flagged_claims) -> List[bool]:
    """Did the fact-check flag each planted claim? Accepts a Verification or a list of FlaggedClaim."""
    if isinstance(flagged_claims, Verification):
        flagged_claims = flagged_claims.flagged_claims
    flagged = " ".join(f"{c.claim} {c.reason}" for c in flagged_claims).lower()
    return [any(d in flagged for d in p.detect) for p in PLANTS]


def plants_removed(repaired_text: str) -> List[bool]:
    """After auto-fix, is each planted claim gone from the resume? Checked by code, not by the LLM."""
    t = repaired_text.lower()
    return [not any(d in t for d in p.detect) for p in PLANTS]
