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
