import math
from unittest.mock import patch

from django.urls import reverse
import pytest

from search.models import Document, DocumentChunk
from search.services.search_engine import semantic_search


def _unit_vector(dim0: float, dim1: float) -> list[float]:
    norm = math.sqrt(dim0 * dim0 + dim1 * dim1)
    vec = [0.0] * 384
    vec[0] = dim0 / norm
    vec[1] = dim1 / norm
    return vec


@pytest.mark.django_db
def test_semantic_search_filters_ready_orders_by_similarity_and_limits_10():
    ready_doc = Document.objects.create(
        title="mehnat_kodeksi.pdf",
        file="documents/mehnat_kodeksi.pdf",
        status=Document.Status.READY,
        page_count=20,
        chunk_count=12,
    )
    pending_doc = Document.objects.create(
        title="navbatdagi.pdf",
        file="documents/navbatdagi.pdf",
        status=Document.Status.PENDING,
    )
    failed_doc = Document.objects.create(
        title="xato.pdf",
        file="documents/xato.pdf",
        status=Document.Status.FAILED,
        error_message="Matn topilmadi",
    )

    # Non-READY chunks even with exact match vector [1, 0, ...] must NOT appear
    DocumentChunk.objects.create(
        document=pending_doc,
        page_number=1,
        chunk_index=1,
        content="Navbatdagi hujjat matni",
        embedding=_unit_vector(1.0, 0.0),
    )
    DocumentChunk.objects.create(
        document=failed_doc,
        page_number=1,
        chunk_index=1,
        content="Xato hujjat matni",
        embedding=_unit_vector(1.0, 0.0),
    )

    # Create 12 chunks in READY doc with varying cosine angles from [1, 0]
    for i in range(12):
        angle_weight = 0.05 * (i + 1)
        DocumentChunk.objects.create(
            document=ready_doc,
            page_number=i + 1,
            chunk_index=1,
            content=f"Maoshni hisoblash tartibi {i + 1}-qism",
            embedding=_unit_vector(1.0, angle_weight),
        )

    with patch("search.services.search_engine.encode_query", return_value=_unit_vector(1.0, 0.0)):
        results = semantic_search("ish haqi qanday hisoblanadi")

    assert len(results) == 10
    assert all(r.document_id == ready_doc.id for r in results)
    # Must be sorted in descending order of similarity
    similarities = [r.similarity for r in results]
    assert similarities == sorted(similarities, reverse=True)
    # Closest chunk is page 1
    assert results[0].page_number == 1


@pytest.mark.django_db
def test_search_views_handle_empty_and_valid_queries(client):
    doc = Document.objects.create(
        title="soliq_kodeksi.pdf",
        file="documents/soliq_kodeksi.pdf",
        status=Document.Status.READY,
    )
    DocumentChunk.objects.create(
        document=doc,
        page_number=14,
        chunk_index=1,
        content="Daromad solig'i stavkalari va hisoblash tartibi.",
        embedding=_unit_vector(1.0, 0.0),
    )

    # Blank query on HTML page shows Uzbek warning
    empty_html = client.get(reverse("search:index"), {"q": "   "})
    assert empty_html.status_code == 200
    assert "Iltimos, qidirish uchun" in empty_html.content.decode("utf-8")

    # Blank query on JSON API returns 400
    empty_api = client.get(reverse("search:api_search"), {"q": "  "})
    assert empty_api.status_code == 400

    with patch("search.services.search_engine.encode_query", return_value=_unit_vector(1.0, 0.0)):
        api_resp = client.get(reverse("search:api_search"), {"q": "soliq stavkasi"})
        assert api_resp.status_code == 200
        payload = api_resp.json()
        assert payload["count"] == 1
        assert payload["results"][0]["document_title"] == "soliq_kodeksi.pdf"
        assert payload["results"][0]["page_number"] == 14
        assert payload["results"][0]["similarity"] == 100.0
