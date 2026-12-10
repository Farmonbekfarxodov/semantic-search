from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from django.urls import reverse
import pytest

from search.models import Document, DocumentChunk


@pytest.mark.django_db
def test_reject_non_pdf_and_fake_pdf_upload(client, tmp_path: Path):
    with override_settings(MEDIA_ROOT=tmp_path):
        txt_file = SimpleUploadedFile("notes.txt", b"hello world", content_type="text/plain")
        resp = client.post(reverse("search:upload_documents"), {"files": [txt_file]})
        assert resp.status_code == 302
        assert Document.objects.count() == 0

        fake_pdf = SimpleUploadedFile(
            "fake.pdf",
            b"NOT A REAL PDF HEADER",
            content_type="application/pdf",
        )
        resp = client.post(reverse("search:upload_documents"), {"files": [fake_pdf]})
        assert resp.status_code == 302
        assert Document.objects.count() == 0


@pytest.mark.django_db
def test_valid_pdf_upload_and_delete_cleans_db_and_media(client, tmp_path: Path):
    with override_settings(MEDIA_ROOT=tmp_path):
        pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
        valid_pdf = SimpleUploadedFile(
            "nizom.pdf",
            pdf_bytes,
            content_type="application/pdf",
        )

        with patch("search.views.submit_document_for_indexing") as mock_submit:
            resp = client.post(reverse("search:upload_documents"), {"files": [valid_pdf]})

        assert resp.status_code == 302
        assert Document.objects.count() == 1
        doc = Document.objects.first()
        assert doc.title == "nizom.pdf"
        assert doc.status == Document.Status.PENDING
        mock_submit.assert_called_once_with(doc.id)

        stored_path = Path(doc.file.path)
        assert stored_path.exists()

        # Attach a dummy vector chunk to verify CASCADE delete
        DocumentChunk.objects.create(
            document=doc,
            page_number=1,
            chunk_index=1,
            content="Test matn bo'lagi",
            embedding=[0.0] * 384,
        )
        assert DocumentChunk.objects.count() == 1

        del_resp = client.post(reverse("search:delete_document", args=[doc.id]))
        assert del_resp.status_code == 302
        assert Document.objects.count() == 0
        assert DocumentChunk.objects.count() == 0
        assert not stored_path.exists()


@pytest.mark.django_db
def test_health_and_status_endpoints(client):
    Document.objects.create(title="test.pdf", file="documents/test.pdf", status=Document.Status.READY)

    health = client.get(reverse("search:health_check"))
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    status = client.get(reverse("search:document_status"))
    assert status.status_code == 200
    data = status.json()
    assert data["has_active"] is False
    assert len(data["documents"]) == 1
    assert data["documents"][0]["status_display"] == "Qidiruvga tayyor"
