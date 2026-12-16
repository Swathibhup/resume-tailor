# Resume Tailor

[![tests](https://github.com/Swathibhup/resume-tailor/actions/workflows/tests.yml/badge.svg)](https://github.com/Swathibhup/resume-tailor/actions/workflows/tests.yml)

Tailors your resume to a job posting using OpenAI models. The resume and job description are sent in full
(no RAG needed at this size).

**Flow:** upload/paste resume → paste job description → the model analyzes fit and rewrites the resume
(facts only from your original) → optional fact-check pass → download DOCX/Markdown.

## Features

- Match score, matched and missing skills, ATS keywords
- Rewritten resume using only facts from the original (Pydantic structured outputs)
- Second-pass LLM fact-check that flags unsupported claims
- PDF/DOCX/TXT input, DOCX/Markdown export

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env   # then add your OpenAI key to .env
.\.venv\Scripts\streamlit run app.py
```

Then open http://localhost:8501.

## Tests

```powershell
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

35 offline tests run in about 5 seconds and need no API key. GitHub Actions
([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs them on Python 3.11 and 3.12 for every push
and pull request, with no secrets configured. A fake OpenAI client
(`tests/conftest.py`) records each request and returns canned answers, so the LLM code is tested
for free and with the same result every run.

| File | What it covers |
|---|---|
| `tests/test_resume_ai.py` | Prompt, model and schema sent to OpenAI; no-fabrication rules in the system prompt; refusals, empty and cut-off responses; model filtering; schema validation |
| `tests/test_parsing.py` | PDF, DOCX (including tables), TXT/MD extraction; bad bytes; unsupported types |
| `tests/test_export.py` | Markdown/DOCX sections, real Word bullets, regression test for an empty-school bug |
| `tests/test_app.py` | Headless Streamlit UI tests: server key ignored unless `USE_ENV_KEY=1`, input validation, results and fact-check warnings |

## API key and secrets

- **Locally:** put `OPENAI_API_KEY` and `USE_ENV_KEY=1` in `.env` (git-ignored), or paste the key in the sidebar.
- **Hosted:** do **not** set `OPENAI_API_KEY` or `USE_ENV_KEY` on the server. Each visitor pastes their own key
  in the sidebar; it lives only in their session and is never stored.

## Deploy (Streamlit Community Cloud)

1. Sign in at https://share.streamlit.io with GitHub.
2. **Create app** → pick this repository, branch `main`, main file `app.py` → **Deploy**.
3. Leave **Secrets** empty.

## Files

- `app.py` — Streamlit UI
- `resume_ai.py` — OpenAI calls (structured output via Pydantic) for tailoring and fact-checking
- `parsing.py` — PDF/DOCX/TXT text extraction
- `export.py` — DOCX and Markdown rendering
