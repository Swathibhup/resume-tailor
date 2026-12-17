# Resume Tailor

[![tests](https://github.com/Swathibhup/resume-tailor/actions/workflows/tests.yml/badge.svg)](https://github.com/Swathibhup/resume-tailor/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://swathibhup-resume-tailor.streamlit.app)

**Live demo:** https://swathibhup-resume-tailor.streamlit.app (bring your own OpenAI API key; it is used only
for your session and never stored. If the app is asleep, click the wake-up button and wait about 30 seconds.)

Tailors your resume to a job posting using OpenAI models. The resume and job description are sent in full
(no RAG needed at this size).

**Flow:** upload/paste resume → paste job description → the model analyzes fit and rewrites the resume
(facts only from your original) → fact-check → auto-fix flagged claims and re-check → download DOCX/PDF/Markdown in the style of your own resume.

## Features

- Match score, matched and missing skills, ATS keywords
- Rewritten resume using only facts from the original (Pydantic structured outputs)
- Second-pass LLM fact-check that flags unsupported claims
- Verify-and-repair loop: flagged claims are rewritten or removed, then re-checked (max 2 rounds);
  name and contact details are restored by code, never left to the model
- PDF/DOCX/TXT input; DOCX, PDF and Markdown export
- Upload a .docx and the download keeps its formatting: margins, fonts, heading wording, bullets, right-aligned dates
- Project links (GitHub, demo) stay clickable; links not in your original resume are removed by code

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

81 offline tests run in about 5 seconds and need no API key. GitHub Actions
([.github/workflows/tests.yml](.github/workflows/tests.yml)) runs them on Python 3.11 and 3.12 for every push
and pull request, with no secrets configured. A fake OpenAI client
(`tests/conftest.py`) records each request and returns canned answers, so the LLM code is tested
for free and with the same result every run.

| File | What it covers |
|---|---|
| `tests/test_resume_ai.py` | Prompt, model and schema sent to OpenAI; no-fabrication rules in the system prompt; refusals, empty and cut-off responses; verify-and-repair loop (no repair when clean, re-check after repair, stops at 2 rounds, protected fields restored); model filtering; schema validation |
| `tests/test_parsing.py` | PDF, DOCX (including tables), TXT/MD extraction; bad bytes; unsupported types |
| `tests/test_export.py` | Markdown/DOCX sections, real Word bullets, empty-school regression; styled export from an uploaded .docx (fonts, heading wording, page setup, right-aligned dates, bullets, clickable project links, fallback on a broken file); PDF converter missing |
| `tests/test_benchmark.py` | Benchmark scoring and runner logic: keyword matching, fabrication checks, planted claims, cost limit, CI refusal |
| `tests/test_app.py` | Headless Streamlit UI tests: server key ignored unless `USE_ENV_KEY=1`, input validation, results, auto-fix panel, warnings when auto-fix is off or claims remain |

## Evaluation benchmark

Tests check that the code works; the benchmark measures how good the **model's output** is.
It runs 10 fictional resume/job pairs (each person gets one good-fit and one stretch job) through
the real app calls and scores them with deterministic code in [benchmark/metrics.py](benchmark/metrics.py).

```powershell
.\.venv\Scripts\python benchmark\run_eval.py --dry-run                       # free: validate data, estimate cost
.\.venv\Scripts\python benchmark\run_eval.py --model gpt-4.1-mini --max-cost 1
```

Safety: local only (refuses to run in CI), cost limit, fails fast if the model is unavailable or has no known price.

**Latest results: `gpt-4.1-mini`** (10 pairs, 52 API calls, total cost $0.04)

| Metric | Result |
|---|---|
| Hard-fact fabrications (employers, titles, years, degrees, certs, contact) | **0** |
| Fact-check recall on 3 planted fake claims per pair | **100%** (30/30) |
| Auto-fix: planted fake claims removed (checked by code, not the LLM) | **100%** (30/30) |
| Auto-fix: planted pairs passing the fact-check after repair | **10/10**, all in 1 round |
| Auto-fix: keyword coverage kept | 51% → 51% (no real content lost) |
| Fit ranking (good-fit job scored above stretch job) | **5/5** (mean score 92 vs 27) |
| ATS keyword coverage, good-fit pairs | 88% → 90% |
| ATS keyword coverage, stretch pairs | 10% → 12% (both gains checked: supported rewording) |
| Fact-check flags on normal output | 1 (an unsupported summary line), fixed by auto-fix |
| Latency: tailor / fact-check / repair (only when flagged) | 8.2 s / 1.0 s / 5.5 s |
| Cost per user run (tailor + fact-check + auto-fix) | ~$0.002 |

How auto-fix is measured: 3 fake claims (a skill, a revenue metric, a certification) are injected into each
tailored resume, then verify → repair → verify runs. Code checks that the fake text is gone from the
repaired resume and that keyword coverage did not drop.

Limitations: small synthetic dataset; good-fit resumes closely mirror their jobs, so coverage starts high;
one run per pair, and results vary slightly between runs (the previous run had 2 clean-output flags, this one 1);
keyword lists labeled by one person.

## API key and secrets

- **Locally:** put `OPENAI_API_KEY` and `USE_ENV_KEY=1` in `.env` (git-ignored), or paste the key in the sidebar.
- **Hosted:** do **not** set `OPENAI_API_KEY` or `USE_ENV_KEY` on the server. Each visitor pastes their own key
  in the sidebar; it lives only in their session and is never stored.

### Public-deployment hardening

- Visitors must enter their own OpenAI key; the server key is used only when `USE_ENV_KEY=1` (local only)
- Uploads limited to 5 MB (`.streamlit/config.toml`); resume and job text capped at 20,000 / 15,000 characters,
  checked on the server before any API call
- Privacy note in the app: inputs go to OpenAI with the visitor's key and are not saved by the app
- Dependencies pinned to tested versions in `requirements.txt`, so a library release cannot break the live demo

## Deploy (Streamlit Community Cloud)

Live at https://swathibhup-resume-tailor.streamlit.app. To deploy your own copy:

1. Sign in at https://share.streamlit.io with GitHub.
2. **Create app** → pick this repository, branch `main`, main file `app.py`.
3. **Advanced settings** → Python 3.12 (the version CI tests), and leave **Secrets** empty → **Deploy**.

## Files

- `app.py` — Streamlit UI
- `resume_ai.py` — OpenAI calls (structured output via Pydantic) for tailoring, fact-checking and repair
- `parsing.py` — PDF/DOCX/TXT text extraction
- `export.py` — DOCX (default or in the uploaded resume's style), PDF and Markdown rendering
- `packages.txt` — LibreOffice and metric-compatible fonts for the hosted app's PDF export (locally, Microsoft Word is used if LibreOffice is absent)
