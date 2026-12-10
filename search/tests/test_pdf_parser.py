from pathlib import Path

import pymupdf
import pytest

from search.services.pdf_parser import (
    EmptyPDFTextError,
    extract_pdf_pages,
    normalize_uzbek_text,
)


def _create_pdf(path: Path, pages_text: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text.strip():
            html = text.replace("\n", "<br>")
            page.insert_htmlbox((72, 72, 520, 720), html)
    doc.save(str(path))
    doc.close()
    return path


def test_normalize_uzbek_apostrophes():
    raw = "O‘zbekiston, O’zbekiston, Oʻzbekiston, O`zbekiston, maʼlumot"
    normalized = normalize_uzbek_text(raw)
    assert normalized == "O'zbekiston, O'zbekiston, O'zbekiston, O'zbekiston, ma'lumot"


def test_normalize_hyphenation_and_whitespace():
    raw = "Ish haqi hisob-\nlanadi   va\t\tbo‘sh   qatorlar\n\n\nto‘g‘rilanadi."
    normalized = normalize_uzbek_text(raw)
    assert normalized == "Ish haqi hisoblanadi va bo'sh qatorlar to'g'rilanadi."


def test_extract_pdf_pages_preserves_page_numbers(tmp_path: Path):
    pdf_path = _create_pdf(
        tmp_path / "sample.pdf",
        [
            "Birinchi sahifada ish haqi va mehnat shartnomasi haqida yozilgan.",
            "Ikkinchi sahifada esa yillik ta’til hisob-\nlanishi keltirilgan.",
        ],
    )
    parsed = extract_pdf_pages(pdf_path)
    assert parsed.page_count == 2
    assert len(parsed.pages) == 2
    assert parsed.pages[0].page_number == 1
    assert "Birinchi sahifada" in parsed.pages[0].text
    assert parsed.pages[1].page_number == 2
    assert "ta'til hisoblanishi" in parsed.pages[1].text


def test_extract_pdf_pages_raises_on_empty_pdf(tmp_path: Path):
    pdf_path = _create_pdf(tmp_path / "empty.pdf", ["", "   "])
    with pytest.raises(EmptyPDFTextError):
        extract_pdf_pages(pdf_path)
