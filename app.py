"""Resume Tailor MVP - Streamlit UI."""
import os

import openai
import streamlit as st
from dotenv import load_dotenv

from export import pdf_available, to_docx, to_markdown, to_pdf
from parsing import extract_text
from resume_ai import (DEFAULT_MODEL, CheckedResume, RefusalError, list_chat_models, tailor_resume,
                       verify_and_repair, verify_resume)

load_dotenv()

# Input limits keep each run small and cheap and protect the shared free server.
MAX_RESUME_CHARS = 20_000      # ~8 pages of text
MAX_JOB_CHARS = 15_000
MAX_PREFERENCES_CHARS = 300

st.set_page_config(page_title="Resume Tailor", page_icon="📄", layout="wide")
st.title("📄 Resume Tailor")
st.caption("Tailor your resume to a job posting. Uses only facts from your resume - nothing is invented.")
st.info("🔒 **Privacy:** your resume and the job description are sent to OpenAI using **your own API key** "
        "to generate the result. This app does not save your files, text or key; they are cleared when you "
        "close the page.")

# ---------- Sidebar: API key ----------
with st.sidebar:
    st.header("Settings")
    # A server-side key is used only when USE_ENV_KEY=1 (set it in your local .env).
    # On a public deployment leave it unset, so visitors must bring their own key
    # and can never spend yours.
    use_env_key = os.getenv("USE_ENV_KEY") == "1"
    env_key = os.getenv("OPENAI_API_KEY", "") if use_env_key else ""
    key_input = st.text_input(
        "OpenAI API key",
        type="password",
        help="Your key is used only for this session and is never stored. "
        "Get one at https://platform.openai.com/api-keys",
    )
    api_key = key_input or env_key or None
    st.write("API key:", "✅ found" if api_key else "⚠️ not set")

    model = DEFAULT_MODEL
    if api_key:
        @st.cache_data(show_spinner=False, ttl=3600)
        def _models(key: str):
            return list_chat_models(key)

        try:
            options = _models(api_key)
            model = st.selectbox("Model", options) if options else st.text_input("Model", DEFAULT_MODEL)
        except openai.AuthenticationError:
            st.error("This API key was rejected by OpenAI.")
        except Exception:  # noqa: BLE001 - fall back to manual entry
            model = st.text_input("Model", DEFAULT_MODEL)
    run_verify = st.checkbox("Fact-check the tailored resume", value=True)
    auto_fix = st.checkbox("Auto-fix flagged claims", value=True, disabled=not run_verify,
                           help="Rewrites or removes claims the fact-check could not find in your resume, then checks again.")
    st.markdown("---")
    st.caption("Powered by OpenAI")

# ---------- Inputs ----------
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Your resume")
    upload = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt", "md"])
    resume_text = ""
    template = upload.getvalue() if upload is not None and upload.name.lower().endswith(".docx") else None
    if upload is not None:
        try:
            resume_text = extract_text(upload.name, upload.getvalue())
        except Exception as e:  # noqa: BLE001 - show any parsing problem to the user
            st.error(f"Could not read file: {e}")
    resume_text = st.text_area("...or paste / edit resume text", value=resume_text, height=320)

with col2:
    st.subheader("2. Job description")
    job_text = st.text_area(
        "Paste the job posting (from LinkedIn, Indeed, Naukri, company site, etc.)", height=390
    )

extra = st.text_input("Optional preferences (e.g. 'keep it to one page', 'emphasize leadership')",
                      max_chars=MAX_PREFERENCES_CHARS)

go = st.button("✨ Tailor my resume", type="primary", use_container_width=True)

if go:
    if not api_key:
        st.error("Add your OpenAI API key in the sidebar (or a .env file) first.")
    elif len(resume_text.strip()) < 100:
        st.error("Please provide your resume (at least a few lines).")
    elif len(job_text.strip()) < 100:
        st.error("Please paste the full job description.")
    elif len(resume_text) > MAX_RESUME_CHARS:
        st.error(f"Your resume is too long ({len(resume_text):,} characters; the limit is {MAX_RESUME_CHARS:,}). "
                 "Please shorten it.")
    elif len(job_text) > MAX_JOB_CHARS:
        st.error(f"The job description is too long ({len(job_text):,} characters; the limit is {MAX_JOB_CHARS:,}). "
                 "Please paste only the posting.")
    else:
        try:
            with st.spinner("Analyzing the job and tailoring your resume..."):
                result = tailor_resume(resume_text, job_text, extra, api_key=api_key, model=model)
            checked = None
            if run_verify and auto_fix:
                with st.spinner("Fact-checking and fixing any unsupported claims..."):
                    checked = verify_and_repair(resume_text, result.resume, api_key=api_key, model=model)
                result = result.model_copy(update={"resume": checked.resume})
            elif run_verify:
                with st.spinner("Fact-checking against your original resume..."):
                    v = verify_resume(resume_text, result.resume, api_key=api_key, model=model)
                checked = CheckedResume(resume=result.resume, verification=v, initial_flags=v.flagged_claims)
            st.session_state["result"] = result
            st.session_state["check"] = checked
            st.session_state["original"] = resume_text
            st.session_state["template"] = template   # uploaded .docx, reused for the download's styling
        except openai.AuthenticationError:
            st.error("Invalid API key.")
        except openai.RateLimitError:
            st.error("Rate limited or out of credits on your OpenAI account. Check billing, then try again.")
        except openai.APIConnectionError:
            st.error("Network error - check your internet connection.")
        except openai.APIStatusError as e:
            st.error(f"API error ({e.status_code}): {e.message}")
        except RefusalError as e:
            st.warning(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"Something went wrong: {e}")

@st.cache_data(show_spinner="Creating PDF...", max_entries=8)
def _pdf(docx_bytes: bytes):
    return to_pdf(docx_bytes)


# ---------- Results ----------
result = st.session_state.get("result")
if result:
    a = result.analysis
    st.markdown("---")
    st.subheader(f"Results for: {a.job_title}" + (f" @ {a.company}" if a.company else ""))

    m1, m2, m3 = st.columns(3)
    m1.metric("Original match score", f"{a.match_score}/100")
    m2.metric("Matched skills", len(a.matched_skills))
    m3.metric("Missing skills", len(a.missing_skills))

    t_resume, t_analysis, t_changes, t_compare = st.tabs(
        ["Tailored resume", "Gap analysis", "Changes & tips", "Side by side"]
    )

    md = to_markdown(result.resume)
    with t_resume:
        check = st.session_state.get("check")
        if check is not None:
            v = check.verification
            if check.rounds:
                n = len(check.initial_flags)
                with st.expander(f"🛠️ Auto-fixed {n} claim(s) the fact-check could not find in your resume", expanded=True):
                    for c in check.initial_flags:
                        st.markdown(f"- Flagged: **{c.claim}** — {c.reason}")
                    for f in check.fixes:
                        st.markdown(f"- Fix: {f}")
            if v.flagged_claims:
                st.warning("Fact-check flagged claims not found in your original resume - review or remove them:")
                for c in v.flagged_claims:
                    st.markdown(f"- **{c.claim}** — {c.reason}")
            elif check.rounds:
                st.success("Fact-check passed after auto-fix: every claim is now supported by your original resume.")
            else:
                st.success("Fact-check passed: every claim is supported by your original resume.")
        st.markdown(md)
        template = st.session_state.get("template")
        docx_bytes = to_docx(result.resume, template=template)
        safe = "".join(ch for ch in result.resume.name if ch.isalnum() or ch in " _-").strip() or "resume"
        base = f"{safe} - {a.job_title}".replace("/", "-")
        st.caption("The Word and PDF files use the formatting of your uploaded .docx." if template else
                   "Tip: upload your resume as a .docx to get the download in your own formatting.")
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Download DOCX", docx_bytes, file_name=f"{base}.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           use_container_width=True)
        pdf_bytes = _pdf(docx_bytes) if pdf_available() else None
        if pdf_bytes:
            d2.download_button("⬇️ Download PDF", pdf_bytes, file_name=f"{base}.pdf", mime="application/pdf",
                               use_container_width=True)
        else:
            d2.caption("PDF download needs LibreOffice or Microsoft Word on the machine running the app.")
        d3.download_button("⬇️ Download Markdown", md, file_name=f"{safe}.md", use_container_width=True)

    with t_analysis:
        c1, c2 = st.columns(2)
        c1.markdown("**✅ Matched skills**")
        c1.write(", ".join(a.matched_skills) or "—")
        c2.markdown("**❌ Missing skills**")
        c2.write(", ".join(a.missing_skills) or "—")
        st.markdown("**🔑 Key ATS keywords**")
        st.write(", ".join(a.key_keywords) or "—")

    with t_changes:
        st.markdown("**What changed**")
        for c in result.changes_made:
            st.markdown(f"- {c}")
        st.markdown("**Suggestions to close gaps**")
        for s in result.suggestions:
            st.markdown(f"- {s}")

    with t_compare:
        l, r = st.columns(2)
        l.markdown("**Original**")
        l.text(st.session_state.get("original", ""))
        r.markdown("**Tailored**")
        r.markdown(md)
