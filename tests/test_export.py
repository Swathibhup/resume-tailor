"""Tests for DOCX and Markdown export (export.py)."""
from io import BytesIO

from docx import Document

from export import to_docx, to_markdown


def test_markdown_has_all_sections_in_order(sample_resume):
    md = to_markdown(sample_resume)
    order = ["# Jane Doe", "## Summary", "## Skills", "## Experience",
             "## Projects", "## Education", "## Certifications"]
    positions = [md.index(h) for h in order]
    assert positions == sorted(positions)
    assert "- Led AI-driven test case generation." in md
    assert "**Test Manager - Acme Insurance**  (2022 - Present)" in md


def test_markdown_skips_empty_sections(sample_resume):
    bare = sample_resume.model_copy(update={"projects": [], "education": [], "certifications": [], "headline": ""})
    md = to_markdown(bare)
    for heading in ["## Projects", "## Education", "## Certifications"]:
        assert heading not in md


def test_education_without_school_has_no_dangling_dash(sample_resume):
    # Regression test: an empty school once produced "Bachelor's Degree - ".
    md = to_markdown(sample_resume)
    assert "**B.Tech in ECE**  (2003 - 2007)" in md
    assert "B.Tech in ECE - " not in md
    doc_text = "\n".join(p.text for p in Document(BytesIO(to_docx(sample_resume))).paragraphs)
    assert "B.Tech in ECE - " not in doc_text


def test_docx_opens_and_contains_resume_content(sample_resume):
    doc = Document(BytesIO(to_docx(sample_resume)))
    paragraphs = doc.paragraphs
    text = "\n".join(p.text for p in paragraphs)

    assert paragraphs[0].text == "Jane Doe"
    assert "jane@example.com | 555-0100" in text
    assert "Selenium, Python, Prompt Engineering" in text
    bullets = [p.text for p in paragraphs if p.style.name == "List Bullet"]
    assert "Led AI-driven test case generation." in bullets      # real Word bullets (ATS-friendly)
    assert "ISTQB Foundation" in bullets


# ---------- Styled export: the download reuses the uploaded resume's formatting ----------

import copy as _copy

import pytest
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

import export
from resume_ai import Project


def _run(p, text, bold=False, font="Georgia", size=11):
    r = p.add_run(text)
    r.bold, r.font.name, r.font.size = bold, font, Pt(size)
    return r


def _link(doc, p, text, url):
    rid = doc.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    r.append(t)
    h.append(r)
    p._p.append(h)


def _template() -> bytes:
    """A small resume in a distinctive style: Georgia, 'Work History' heading, right-aligned dates, links."""
    doc = Document()
    doc.sections[0].left_margin = Inches(0.6)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; _run(p, "Jane Doe", True, size=20)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; _run(p, "jane@example.com | 555-0100")
    _run(doc.add_paragraph(), "Work History", True, font="Verdana", size=13)
    p = doc.add_paragraph(); p.paragraph_format.tab_stops.add_tab_stop(Inches(7), WD_TAB_ALIGNMENT.RIGHT)
    _run(p, "Acme Insurance", True); _run(p, "\t2022 - Present", True)
    _run(doc.add_paragraph(), "Test Manager", True)
    _run(doc.add_paragraph(style="List Bullet"), "Led testing.")
    _run(doc.add_paragraph(), "Ran the regression suite for claims.")
    _run(doc.add_paragraph(), "Projects", True, font="Verdana", size=13)
    _run(doc.add_paragraph(), "Resume Tailor (Personal Project)", True)
    p = doc.add_paragraph(); _run(p, "GitHub: ", True); _link(doc, p, "github.com/jane/resume-tailor", "https://github.com/jane/resume-tailor")
    _run(doc.add_paragraph(style="List Bullet"), "Built an LLM app.")
    buf = BytesIO(); doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def styled(sample_resume):
    r = sample_resume.model_copy(update={"projects": [
        Project(name="Resume Tailor", description="LLM resume tailoring app.", links=["GitHub: github.com/jane/resume-tailor"])]})
    return Document(BytesIO(to_docx(r, template=_template())))


def _para(doc, starts):
    return next(p for p in doc.paragraphs if p.text.startswith(starts))


def test_styled_docx_keeps_fonts_headings_and_page_setup(styled):
    assert styled.paragraphs[0].text == "Jane Doe" and styled.paragraphs[0].runs[0].font.size == Pt(20)
    heading = _para(styled, "Work History")             # the template's own heading wording and font
    assert heading.runs[0].font.name == "Verdana" and heading.runs[0].bold
    assert styled.sections[0].left_margin == Inches(0.6)
    assert _para(styled, "Led AI-driven").runs[0].font.name == "Georgia"


def test_styled_docx_right_aligns_dates_and_splits_company_and_title(styled):
    job = _para(styled, "Acme Insurance")
    assert job.text == "Acme Insurance\t2022 - Present"
    assert any(t.alignment == WD_TAB_ALIGNMENT.RIGHT for t in job.paragraph_format.tab_stops)
    texts = [p.text for p in styled.paragraphs]
    assert texts[texts.index(job.text) + 1] == "Test Manager"


def test_styled_docx_uses_real_bullets(styled):
    assert _para(styled, "Led AI-driven").style.name == "List Bullet"


def test_styled_docx_keeps_clickable_project_links(styled):
    texts = [p.text for p in styled.paragraphs]
    assert "GitHub: github.com/jane/resume-tailor" in texts
    links = styled.element.body.findall(".//" + qn("w:hyperlink"))
    assert len(links) == 1
    target = styled.part.rels[links[0].get(qn("r:id"))].target_ref
    assert target == "https://github.com/jane/resume-tailor"
    # matched to the template title "Resume Tailor (Personal Project)" despite the suffix
    assert texts[texts.index("GitHub: github.com/jane/resume-tailor") - 1] == "Resume Tailor"


def test_broken_template_falls_back_to_default_layout(sample_resume):
    doc = Document(BytesIO(to_docx(sample_resume, template=b"not a docx")))
    assert doc.paragraphs[0].text == "Jane Doe"
    assert any(p.style.name == "List Bullet" for p in doc.paragraphs)


def test_links_show_in_default_docx_and_markdown(sample_resume):
    r = sample_resume.model_copy(update={"projects": [
        Project(name="Resume Tailor", description="App.", links=["GitHub: github.com/jane/rt"])]})
    assert "GitHub: github.com/jane/rt" in to_markdown(r)
    assert "GitHub: github.com/jane/rt" in [p.text for p in Document(BytesIO(to_docx(r))).paragraphs]


def test_to_pdf_returns_none_without_a_converter(monkeypatch):
    monkeypatch.setattr(export, "_soffice", lambda: None)
    monkeypatch.setattr(export.sys, "platform", "linux")
    assert export.pdf_available() is False
    assert export.to_pdf(b"docx") is None
