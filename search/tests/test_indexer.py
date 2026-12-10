from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
import pymupdf
import pytest

from search.models import Document, DocumentChunk
from search.services.indexer import process_document


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text.strip():
            page.insert_htmlbox((72, 72, 520, 720), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.django_db
def test_process_document_marks_ready_and_stores_chunks(tmp_path: Path):
    pdf_bytes = _make_pdf_bytes(
        [
            "Birinchi sahifada mehnat shartnomasi va ish haqi hisoblash tartibi yozilgan.",
            "Ikkinchi sahifada yillik ta'til va dam olish kunlari keltirilgan.",
        ]
    )
    with override_settings(MEDIA_ROOT=tmp_path):
        doc = Document.objects.create(
            title="kodeks.pdf",
            file=SimpleUploadedFile("kodeks.pdf", pdf_bytes, content_type="application/pdf"),
            status=Document.Status.PENDING,
        )

        with patch(
            "search.services.indexer.encode_passages",
            side_effect=lambda texts: [[0.1] * 384 for _ in texts],
        ):
            process_document(doc.id)

        doc.refresh_from_db()
        assert doc.status == Document.Status.READY
        assert doc.page_count == 2
        assert doc.chunk_count == 2
        assert doc.error_message == ""
        assert DocumentChunk.objects.filter(document=doc).count() == 2


@pytest.mark.django_db
def test_process_document_marks_failed_on_scanned_empty_pdf(tmp_path: Path):
    pdf_bytes = _make_pdf_bytes(["", "   "])
    with override_settings(MEDIA_ROOT=tmp_path):
        doc = Document.objects.create(
            title="skaner.pdf",
            file=SimpleUploadedFile("skaner.pdf", pdf_bytes, content_type="application/pdf"),
            status=Document.Status.PENDING,
        )

        process_document(doc.id)

        doc.refresh_from_db()
        assert doc.status == Document.Status.FAILED
        assert "matn ajratib bo'lmadi" in doc.error_message
        assert DocumentChunk.objects.filter(document=doc).count() == 0
