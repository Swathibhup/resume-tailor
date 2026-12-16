"""Tests for resume file parsing (parsing.py).

Each test builds its input file in memory, so no binary fixtures are stored in the repo.
"""
from io import BytesIO

import pytest
from docx import Document

from parsing import extract_text


def make_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF containing `text` (valid enough for pypdf to read)."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


def make_docx(paragraphs, table_rows=()) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_pdf_text_is_extracted():
    assert "Jane Doe QA Test Manager" in extract_text("resume.pdf", make_pdf("Jane Doe QA Test Manager"))


def test_docx_paragraphs_and_tables_are_extracted():
    # Many resumes keep skills in a table; those cells must not be lost.
    data = make_docx(["Jane Doe", "Test Manager"], table_rows=[("Languages", "Python, SQL")])
    text = extract_text("resume.docx", data)
    assert "Jane Doe" in text and "Test Manager" in text
    assert "Languages | Python, SQL" in text


@pytest.mark.parametrize("name", ["resume.txt", "resume.md"])
def test_plain_text_is_decoded_and_trimmed(name):
    assert extract_text(name, "  Jane Doe\nSelenium  \n".encode("utf-8")) == "Jane Doe\nSelenium"


def test_invalid_utf8_bytes_do_not_crash():
    assert extract_text("resume.txt", b"Jane \xff\xfe Doe") == "Jane  Doe"


def test_extension_is_case_insensitive():
    assert extract_text("RESUME.TXT", b"Jane") == "Jane"


@pytest.mark.parametrize("name", ["resume.doc", "resume.png", "resume"])
def test_unsupported_types_are_rejected(name):
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(name, b"data")
