from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf
from django.conf import settings


APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "ʻ": "'",
        "`": "'",
        "ʼ": "'",
        "´": "'",
        "′": "'",
    }
)


class EmptyPDFTextError(ValueError):
    """Raised when extracted text from a PDF is empty or too short."""


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class ParsedPDF:
    page_count: int
    pages: list[ParsedPage]


def normalize_uzbek_text(raw_text: str) -> str:
    """Normalize Uzbek apostrophes, hyphenated line breaks, and whitespace."""
    if not raw_text:
        return ""

    text = raw_text.translate(APOSTROPHE_TRANSLATION)
    # Remove soft hyphens and join words broken across lines with '-'
    text = re.sub(r"\u00ad\r?\n\s*", "", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<!\s)-\r?\n\s*", "", text)
    # Collapse all repeated spaces, tabs, and newlines into a single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_pdf_pages(file_path: str | Path) -> ParsedPDF:
    """Extract and normalize text page-by-page from a PDF file."""
    min_length = getattr(settings, "MIN_DOCUMENT_TEXT_LENGTH", 20)
    pages: list[ParsedPage] = []

    with pymupdf.open(str(file_path)) as doc:
        page_count = len(doc)
        for index, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            normalized = normalize_uzbek_text(raw_text)
            if normalized:
                pages.append(ParsedPage(page_number=index, text=normalized))

    total_chars = sum(len(p.text) for p in pages)
    if total_chars < min_length:
        raise EmptyPDFTextError(
            "PDF ichidan matn ajratib bo'lmadi — ehtimol skaner qilingan rasm-PDF"
        )

    return ParsedPDF(page_count=page_count, pages=pages)
