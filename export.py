"""Render a TailoredResume to an ATS-friendly DOCX and to Markdown."""
from io import BytesIO

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from resume_ai import TailoredResume


def to_docx(r: TailoredResume) -> bytes:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    name = doc.add_paragraph()
    name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = name.add_run(r.name)
    run.bold = True
    run.font.size = Pt(18)

    contact = doc.add_paragraph(r.contact_line)
    contact.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if r.headline:
        h = doc.add_paragraph()
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h.add_run(r.headline).italic = True

    def section(title: str):
        doc.add_heading(title.upper(), level=2)

    section("Summary")
    doc.add_paragraph(r.summary)

    if r.skills:
        section("Skills")
        doc.add_paragraph(", ".join(r.skills))

    if r.experience:
        section("Experience")
        for e in r.experience:
            p = doc.add_paragraph()
            p.add_run(f"{e.title} - {e.company}").bold = True
            meta = " | ".join(x for x in [e.location, e.dates] if x)
            if meta:
                p.add_run(f"    {meta}")
            for b in e.bullets:
                doc.add_paragraph(b, style="List Bullet")

    if r.projects:
        section("Projects")
        for pr in r.projects:
            p = doc.add_paragraph()
            p.add_run(pr.name + ": ").bold = True
            p.add_run(pr.description)

    if r.education:
        section("Education")
        for ed in r.education:
            p = doc.add_paragraph()
            p.add_run(" - ".join(x for x in [ed.degree, ed.school] if x)).bold = True
            if ed.dates:
                p.add_run(f"    {ed.dates}")
            if ed.details:
                doc.add_paragraph(ed.details)

    if r.certifications:
        section("Certifications")
        for c in r.certifications:
            doc.add_paragraph(c, style="List Bullet")

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def to_markdown(r: TailoredResume) -> str:
    lines = [f"# {r.name}", r.contact_line, ""]
    if r.headline:
        lines += [f"*{r.headline}*", ""]
    lines += ["## Summary", r.summary, ""]
    if r.skills:
        lines += ["## Skills", ", ".join(r.skills), ""]
    if r.experience:
        lines.append("## Experience")
        for e in r.experience:
            meta = " | ".join(x for x in [e.location, e.dates] if x)
            lines.append(f"**{e.title} - {e.company}**" + (f"  ({meta})" if meta else ""))
            lines += [f"- {b}" for b in e.bullets]
            lines.append("")
    if r.projects:
        lines.append("## Projects")
        lines += [f"- **{p.name}:** {p.description}" for p in r.projects]
        lines.append("")
    if r.education:
        lines.append("## Education")
        for ed in r.education:
            title = " - ".join(x for x in [ed.degree, ed.school] if x)
            lines.append(f"**{title}**" + (f"  ({ed.dates})" if ed.dates else ""))
            if ed.details:
                lines.append(ed.details)
        lines.append("")
    if r.certifications:
        lines.append("## Certifications")
        lines += [f"- {c}" for c in r.certifications]
    return "\n".join(lines)
