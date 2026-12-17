"""Render a TailoredResume to DOCX (optionally in the style of the uploaded resume), PDF and Markdown."""
import copy
import os
import re
import shutil
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

from resume_ai import TailoredResume

_SECTIONS = {   # section kind -> heading wordings people use
    "summary": {"summary", "professional summary", "profile", "professional profile", "objective",
                "career objective", "career summary", "about me"},
    "skills": {"skills", "technical skills", "core skills", "key skills", "core competencies", "skills summary",
               "technologies", "tools & technologies"},
    "experience": {"experience", "professional experience", "work experience", "employment",
                   "employment history", "work history", "career history"},
    "projects": {"projects", "personal projects", "key projects", "selected projects"},
    "education": {"education", "academic background", "education & training"},
    "certifications": {"certifications", "certificates", "certifications & training", "licenses & certifications"},
}
_SECTION_WORDS = set().union(*_SECTIONS.values()) | {"training", "achievements", "awards", "publications"}
_YEAR = re.compile(r"\b(19|20)\d{2}\b|present|current", re.I)
_CONTACT = re.compile(r"@|linkedin|github|\+?\d[\d ().-]{7,}\d", re.I)


def to_docx(r: TailoredResume, template: Optional[bytes] = None) -> bytes:
    """
    Build the tailored resume as a Word file. When `template` (the uploaded .docx) is given, the output
    reuses its page setup, fonts, heading style, bullets and right-aligned date tabs; if that fails for
    any reason, the default ATS-friendly layout is returned instead.
    """
    if template:
        try:
            return _to_docx_like(r, template)
        except Exception:  # noqa: BLE001 - an unusual template must never block the download
            pass
    return _to_docx_default(r)


def _to_docx_default(r: TailoredResume) -> bytes:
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
            if pr.links:
                doc.add_paragraph("  |  ".join(pr.links))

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


# ---------- Styled DOCX: reuse the uploaded resume's own formatting ----------

def _has_num(p) -> bool:
    """A list paragraph: numbering on the paragraph itself, or a list style such as Word's "List Bullet"."""
    if p.pPr is None:
        return False
    if p.pPr.find(qn("w:numPr")) is not None:
        return True
    style = (p.pPr.find(qn("w:pStyle")).get(qn("w:val")) or "").lower() if p.pPr.find(qn("w:pStyle")) is not None else ""
    return "list" in style and "paragraph" not in style


def _runs(p):
    return p.findall(".//" + qn("w:r"))


def _text(p) -> str:
    return "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()


def _full_text(p) -> str:
    out = []
    for el in p.iter():
        if el.tag == qn("w:t"):
            out.append(el.text or "")
        elif el.tag == qn("w:tab") and el.getparent().tag == qn("w:r"):
            out.append("\t")
    return "".join(out)


def _bold(p) -> bool:
    for r in _runs(p):
        if "".join(t.text or "" for t in r.iter(qn("w:t"))).strip():
            b = r.find(qn("w:rPr") + "/" + qn("w:b"))
            return b is not None and b.get(qn("w:val")) not in ("0", "false")
    return False


def _is_heading(p) -> bool:
    t = _text(p).rstrip(":").strip()
    if not t or _has_num(p) or len(t.split()) > 4:
        return False
    return t.lower() in _SECTION_WORDS or (t.isupper() and _bold(p))


def _rpr(p, last: bool = False):
    runs = [r for r in _runs(p) if "".join(t.text or "" for t in r.iter(qn("w:t"))).strip()]
    if not runs:
        return None
    rpr = runs[-1 if last else 0].find(qn("w:rPr"))
    return copy.deepcopy(rpr) if rpr is not None else None


def _para(proto, parts, drop_num: bool = False):
    """New paragraph with the prototype's paragraph formatting; parts = [(text, rPr), ...]. "\t" becomes a tab."""
    p = OxmlElement("w:p")
    if proto is not None and proto.pPr is not None:
        ppr = copy.deepcopy(proto.pPr)
        rpr_mark = ppr.find(qn("w:rPr"))
        if rpr_mark is not None:
            ppr.remove(rpr_mark)
        if drop_num:
            num = ppr.find(qn("w:numPr"))
            if num is not None:
                ppr.remove(num)
        p.append(ppr)
    for text, rpr in parts:
        if not text:
            continue
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        for i, chunk in enumerate(text.split("\t")):
            if i:
                r.append(OxmlElement("w:tab"))
            if chunk:
                t = OxmlElement("w:t")
                t.text = chunk
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                r.append(t)
        p.append(r)
    return p


def _first(*els):
    """First element that is not None (lxml elements with no children are falsy, so `a or b` is unsafe)."""
    return next((e for e in els if e is not None), None)


def _right_tab(p) -> bool:
    if p.pPr is None:
        return False
    return any(t.get(qn("w:val")) in ("right", "end") for t in p.pPr.iter(qn("w:tab")))


def _profile(doc) -> dict:
    """Pick one real paragraph of each kind from the template to copy formatting from."""
    paras = [p for p in doc.element.body if p.tag == qn("w:p")]
    filled = [p for p in paras if _text(p)]
    if len(filled) < 3:
        raise ValueError("template too short")
    headings = [p for p in filled if _is_heading(p)]
    if not headings:
        raise ValueError("no section headings found")
    first_h = paras.index(headings[0])
    top = [p for p in filled if paras.index(p) < first_h]
    body = [p for p in paras[first_h:] if _text(p) and not _is_heading(p)]

    contact = next((p for p in top[1:] if _CONTACT.search(_text(p))), None)
    headline = next((p for p in top[1:] if p is not contact), None)
    bullets = [p for p in body if _has_num(p)]
    job = next((p for p in body if "\t" in _full_text(p) and _YEAR.search(_text(p)) and not _has_num(p)), None)
    if job is None:
        job = next((p for p in body if _bold(p) and _YEAR.search(_text(p)) and not _has_num(p)), None)
    title = None
    if job is not None:
        nxt = paras[paras.index(job) + 1] if paras.index(job) + 1 < len(paras) else None
        if nxt is not None and _text(nxt) and _bold(nxt) and not _has_num(nxt) and not _YEAR.search(_text(nxt)):
            title = nxt
    plain = next((p for p in body if not _has_num(p) and not _bold(p)), None)
    label = next((p for p in body if _bold(p) and not _has_num(p) and p is not job), None)
    gap = next((p for p in paras[first_h:] if not _text(p) and not _has_num(p)), None)
    after_h = paras[first_h + 1] if first_h + 1 < len(paras) else None
    before_first = paras[first_h - 1] if first_h > 0 else None
    before_h2 = paras[paras.index(headings[1]) - 1] if len(headings) > 1 else None
    return {
        "name": top[0] if top else filled[0], "contact": contact, "headline": headline,
        "contact_first": contact is not None and headline is not None and top.index(contact) < top.index(headline),
        "heading": headings[0], "bullet": bullets[0] if bullets else None, "job": job, "title": title,
        "plain": plain, "label": label if label is not None else job, "gap": gap,
        "gap_after_heading": after_h is not None and not _text(after_h) and not _has_num(after_h),
        "gap_before_heading": before_h2 is not None and not _text(before_h2) and not _has_num(before_h2),
        "heading_upper": _text(headings[0]).isupper(),
        "heading_text": {kind: _text(h) for h in reversed(headings) for kind, words in _SECTIONS.items()
                         if _text(h).rstrip(":").strip().lower() in words},
        "top_gap": copy.deepcopy(before_first) if before_first is not None and not _text(before_first)
        and not _has_num(before_first) else None,
    }


_LINKISH = re.compile(r"github\.com|gitlab\.com|bitbucket\.org|https?://|www\.|\bdemo:|\blive:|"
                      r"\b[a-z0-9-]+\.(?:app|io|dev|vercel\.app|netlify\.app)\b", re.I)


def _project_link_lines(body) -> dict:
    """{project title paragraph text: [link paragraphs right below it]} from the template."""
    paras = [p for p in body if p.tag == qn("w:p")]
    found = {}
    for i, p in enumerate(paras):
        if _text(p) and _LINKISH.search(_text(p)) and not _has_num(p) and i > 0:
            j = i - 1
            while j >= 0 and (not _text(paras[j]) or _LINKISH.search(_text(paras[j]))):
                j -= 1
            if j >= 0 and not _CONTACT.search(_text(paras[j])) and not _is_heading(paras[j]):
                found.setdefault(_text(paras[j]), []).append(copy.deepcopy(p))
    return found


def _match_links(name: str, link_lines: dict) -> list:
    """Find the template's link lines for a project by its title (exact, prefix or word overlap)."""
    n = name.lower().strip()
    words = set(re.findall(r"[a-z0-9]{3,}", n))
    best, score = None, 0.0
    for title, els in link_lines.items():
        t = title.lower().strip()
        if t == n or t.startswith(n) or n.startswith(t):
            return els
        tw = set(re.findall(r"[a-z0-9]{3,}", t))
        if words and tw:
            s = len(words & tw) / min(len(words), len(tw))
            if s > score:
                best, score = els, s
    return best if score >= 0.6 else []


def _to_docx_like(r: TailoredResume, template: bytes) -> bytes:
    doc = Document(BytesIO(template))
    body = doc.element.body
    pr = _profile(doc)
    originals = {_text(p): copy.deepcopy(p) for p in body if p.tag == qn("w:p") and _text(p)}
    link_lines = _project_link_lines(body)   # read before the body is cleared
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    sect = body.find(qn("w:sectPr"))
    out = []

    def add(el):
        out.append(el)

    def simple(proto, text, last=False, **kw):
        add(_para(proto, [(text, _rpr(proto, last) if proto is not None else None)], **kw))

    def keep_or(proto, text):
        # Unchanged lines (name, contact) are copied as-is, so hyperlinks and mixed formatting survive.
        if text in originals:
            add(copy.deepcopy(originals[text]))
        else:
            simple(proto, text)

    plain = pr["plain"] if pr["plain"] is not None else pr["bullet"]
    plain_drop = pr["plain"] is None
    bullet = pr["bullet"]

    keep_or(pr["name"], r.name)
    head = [("contact", r.contact_line), ("headline", r.headline)]
    if not pr["contact_first"]:
        head.reverse()
    for kind, text in head:
        if text:
            keep_or(pr[kind] if pr[kind] is not None else pr["name"], text)

    first = [True]

    def section(kind, title):
        title = pr["heading_text"].get(kind, title)   # the template's own wording, e.g. "Work History"
        if first[0] and pr["top_gap"] is not None:
            add(copy.deepcopy(pr["top_gap"]))
        elif pr["gap"] is not None and pr["gap_before_heading"] and not first[0]:
            add(copy.deepcopy(pr["gap"]))
        first[0] = False
        keep_or(pr["heading"], title.upper() if pr["heading_upper"] else title)
        if pr["gap"] is not None and pr["gap_after_heading"]:
            add(copy.deepcopy(pr["gap"]))

    def bullets(items):
        for b in items:
            if bullet is not None:
                simple(bullet, b)
            else:
                simple(plain, "\u2022 " + b, drop_num=plain_drop)

    def dated(left, dates, proto):
        if proto is None:
            proto = pr["label"]
        if dates and _right_tab(proto):
            add(_para(proto, [(left, _rpr(proto)), ("\t" + dates, _rpr(proto, last=True))]))
        else:
            add(_para(proto, [(left + (f"    {dates}" if dates else ""), _rpr(proto))]))

    section("summary", "Professional Summary" if not pr["heading_upper"] else "Summary")
    simple(plain, r.summary, last=True, drop_num=plain_drop)
    if r.skills:
        section("skills", "Technical Skills" if not pr["heading_upper"] else "Skills")
        simple(plain, ", ".join(r.skills), last=True, drop_num=plain_drop)
    if r.experience:
        section("experience", "Professional Experience" if not pr["heading_upper"] else "Experience")
        for e in r.experience:
            meta = " | ".join(x for x in [e.location, e.dates] if x) if not _right_tab(_first(pr["job"], pr["label"])) else e.dates
            if pr["title"] is not None:
                left = e.company + (f", {e.location}" if e.location and _right_tab(pr["job"]) else "")
                dated(left, meta, pr["job"])
                simple(pr["title"], e.title)
            else:
                left = f"{e.title} - {e.company}" + (f", {e.location}" if e.location and _right_tab(_first(pr["job"], pr["label"])) else "")
                dated(left, meta, pr["job"])
            bullets(e.bullets)
    if r.projects:
        section("projects", "Projects")
        for pj in r.projects:
            keep_or(pr["label"], pj.name)
            copied = _match_links(pj.name, link_lines)
            if copied:
                for el in copied:
                    add(copy.deepcopy(el))   # original paragraph, hyperlinks and all
            elif pj.links:
                simple(pr["label"], "  |  ".join(pj.links))
            simple(plain, pj.description, last=True, drop_num=plain_drop)
    if r.education:
        section("education", "Education")
        for ed in r.education:
            dated(" - ".join(x for x in [ed.degree, ed.school] if x), ed.dates, pr["job"])
            if ed.details:
                simple(plain, ed.details, last=True, drop_num=plain_drop)
    if r.certifications:
        section("certifications", "Certifications")
        bullets(r.certifications)

    for el in out:
        if sect is not None:
            sect.addprevious(el)
        else:
            body.append(el)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------- PDF ----------

_WORD_PS = r"""
param([string]$In, [string]$Out)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
  $d = $w.Documents.Open($In, $false, $true)
  $d.SaveAs([ref]$Out, [ref]17)
  $d.Close([ref]0)
} finally { $w.Quit() }
"""


def _soffice() -> Optional[str]:
    for cand in ("soffice", "libreoffice"):
        if shutil.which(cand):
            return shutil.which(cand)
    for path in (r"C:\Program Files\LibreOffice\program\soffice.exe",
                 r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
                 "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if os.path.exists(path):
            return path
    return None


def pdf_available() -> bool:
    return _soffice() is not None or sys.platform == "win32"


def to_pdf(docx_bytes: bytes, timeout: int = 120) -> Optional[bytes]:
    """
    Convert a DOCX to PDF so the PDF looks exactly like the Word file. Uses LibreOffice when installed
    (the hosted app installs it via packages.txt), else Microsoft Word on Windows. Returns None if neither works.
    """
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "resume.docx", Path(tmp) / "resume.pdf"
        src.write_bytes(docx_bytes)
        office = _soffice()
        try:
            if office:
                subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(src)],
                               check=True, capture_output=True, timeout=timeout)
            elif sys.platform == "win32":
                script = Path(tmp) / "convert.ps1"
                script.write_text(_WORD_PS, encoding="utf-8")
                subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                "-File", str(script), "-In", str(src), "-Out", str(out)],
                               check=True, capture_output=True, timeout=timeout)
            else:
                return None
        except (subprocess.SubprocessError, OSError):
            return None
        return out.read_bytes() if out.exists() and out.stat().st_size > 0 else None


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
        for p in r.projects:
            lines.append(f"- **{p.name}:** {p.description}" + (f" ({' | '.join(p.links)})" if p.links else ""))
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
