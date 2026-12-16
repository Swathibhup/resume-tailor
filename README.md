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

## Evaluation benchmark

Tests check that the code works; the benchmark measures how good the **model's output** is.
It runs 10 fictional resume/job pairs (each person gets one good-fit and one stretch job) through
the real app calls and scores them with deterministic code in [benchmark/metrics.py](benchmark/metrics.py).

```powershell
.\.venv\Scripts\python benchmark\run_eval.py --dry-run                       # free: validate data, estimate cost
.\.venv\Scripts\python benchmark\run_eval.py --model gpt-4.1-mini --max-cost 1
```

Safety: local only (refuses to run in CI), cost limit, fails fast if the model is unavailable or has no known price.

**Latest results: `gpt-4.1-mini`** (10 pairs, 30 API calls, total cost $0.025)

| Metric | Result |
|---|---|
| Hard-fact fabrications (employers, titles, years, degrees, certs, contact) | **0** |
| Fact-check recall on 3 planted fake claims per pair | **100%** (30/30) |
| Fit ranking (good-fit job scored above stretch job) | **5/5** (mean score 92 vs 25) |
| ATS keyword coverage, good-fit pairs | 88% → 90% |
| ATS keyword coverage, stretch pairs | 10% → 10% (no unsupported keywords added) |
| Fact-check flags on clean output | 2, both false positives (over-strict on rewording) |
| Latency: tailor / fact-check | 8.1 s / 1.0 s |
| Cost per user run (tailor + fact-check) | ~$0.002 |

Limitations: small synthetic dataset; good-fit resumes closely mirror their jobs, so coverage starts high;
one run per pair (no variance measured yet); keyword lists labeled by one person.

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
