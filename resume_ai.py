"""OpenAI calls: tailor a resume to a job description, then verify it."""
from typing import List, Optional

import openai
from pydantic import BaseModel, Field

# Preferred models, best first; the app picks the first one your key can access.
PREFERRED_MODELS = ["gpt-4.1-mini", "gpt-4.1", "gpt-4o", "gpt-4o-mini"]
DEFAULT_MODEL = "gpt-4.1-mini"  # chosen with benchmark/ results; gpt-5 was retired


# ---------- Output schemas ----------

class Experience(BaseModel):
    title: str
    company: str
    location: str = ""
    dates: str = ""
    bullets: List[str]


class Education(BaseModel):
    degree: str
    school: str
    dates: str = ""
    details: str = ""


class Project(BaseModel):
    name: str
    description: str


class TailoredResume(BaseModel):
    name: str
    contact_line: str = Field(description="Email | phone | location | links, copied from the original")
    headline: str = Field(description="Short professional headline aimed at the target role")
    summary: str
    skills: List[str] = Field(description="Most relevant to the job first")
    experience: List[Experience]
    projects: List[Project] = []
    education: List[Education] = []
    certifications: List[str] = []


class JobAnalysis(BaseModel):
    job_title: str
    company: str = ""
    match_score: int = Field(description="0-100 fit of the ORIGINAL resume to the job")
    matched_skills: List[str]
    missing_skills: List[str] = Field(description="Required or preferred skills not evidenced in the resume")
    key_keywords: List[str] = Field(description="Important ATS keywords from the job description")


class TailorResult(BaseModel):
    analysis: JobAnalysis
    resume: TailoredResume
    changes_made: List[str] = Field(description="Plain-language list of what was changed and why")
    suggestions: List[str] = Field(description="Honest tips to close gaps (courses, projects, wording) - never fabricate")


class FlaggedClaim(BaseModel):
    claim: str
    reason: str


class Verification(BaseModel):
    is_faithful: bool
    flagged_claims: List[FlaggedClaim]


# ---------- Prompts ----------

TAILOR_SYSTEM = """You are an expert resume writer and ATS specialist.
You tailor a candidate's resume to a specific job description.

Hard rules:
- Use ONLY facts present in the original resume. Never invent employers, titles, dates, degrees,
  certifications, metrics, tools, or skills the candidate does not show.
- You MAY reorder sections and bullets, rephrase bullets using the job's terminology where it is
  truthful, tighten wording, lead with impact, and drop content irrelevant to the target role.
- Put the most job-relevant skills and bullets first. Keep 3-6 bullets per recent role.
- Skills the job wants but the resume does not evidence go in analysis.missing_skills, never in the resume.
- Keep contact details exactly as in the original."""

VERIFY_SYSTEM = """You are a strict fact-checker for resumes.
Compare a TAILORED resume against the ORIGINAL resume. Flag every claim in the tailored version
(skills, tools, metrics, titles, dates, employers, degrees, achievements) that is not supported by the
original. Rewording of a supported fact is fine. If nothing is unsupported, return an empty list."""


class RefusalError(RuntimeError):
    pass


def _client(api_key: Optional[str]) -> openai.OpenAI:
    return openai.OpenAI(api_key=api_key) if api_key else openai.OpenAI()


def list_chat_models(api_key: Optional[str] = None) -> List[str]:
    """Models this key can use, preferred ones first."""
    ids = {m.id for m in _client(api_key).models.list()}
    preferred = [m for m in PREFERRED_MODELS if m in ids]
    others = sorted(i for i in ids if i.startswith(("gpt-", "o")) and i not in preferred
                    and not any(x in i for x in ("audio", "realtime", "tts", "transcribe", "image", "search", "moderation", "embedding", "instruct")))
    return preferred + others


def _parse(client: openai.OpenAI, model: str, system: str, user: str, schema):
    try:
        completion = client.chat.completions.parse(
            model=model,
            max_completion_tokens=16000,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=schema,
        )
    except openai.LengthFinishReasonError:
        raise RuntimeError("The response was cut off. Try a shorter resume or job description.")
    message = completion.choices[0].message
    if message.refusal:
        raise RefusalError(f"The model declined this request: {message.refusal}")
    if message.parsed is None:
        raise RuntimeError("The model returned no usable output. Please try again.")
    return message.parsed


def tailor_resume(resume_text: str, job_text: str, extra_instructions: str = "",
                  api_key: Optional[str] = None, model: str = DEFAULT_MODEL) -> TailorResult:
    client = _client(api_key)
    user = (
        f"<original_resume>\n{resume_text}\n</original_resume>\n\n"
        f"<job_description>\n{job_text}\n</job_description>\n\n"
    )
    if extra_instructions.strip():
        user += f"<candidate_preferences>\n{extra_instructions.strip()}\n</candidate_preferences>\n\n"
    user += "Analyze the fit, then produce the tailored resume."
    return _parse(client, model, TAILOR_SYSTEM, user, TailorResult)


def verify_resume(resume_text: str, tailored: TailoredResume,
                  api_key: Optional[str] = None, model: str = DEFAULT_MODEL) -> Verification:
    client = _client(api_key)
    user = (
        f"<original_resume>\n{resume_text}\n</original_resume>\n\n"
        f"<tailored_resume>\n{tailored.model_dump_json(indent=2)}\n</tailored_resume>"
    )
    return _parse(client, model, VERIFY_SYSTEM, user, Verification)
