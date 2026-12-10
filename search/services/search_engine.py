from dataclasses import dataclass

from django.conf import settings
from pgvector.django import CosineDistance

from search.models import Document, DocumentChunk
from search.services.embeddings import encode_query


@dataclass(frozen=True)
class SearchResult:
    document_id: int
    document_title: str
    page_number: int
    chunk_index: int
    content: str
    similarity: float

    @property
    def similarity_display(self) -> str:
        return f"{self.similarity:.1f}"


def compute_similarity_percent(distance: float | None) -> float:
    """Convert cosine distance (1 - cos) into percentage [0.0 .. 100.0]."""
    if distance is None:
        return 0.0
    similarity = max(0.0, 1.0 - float(distance)) * 100.0
    return round(min(similarity, 100.0), 1)


def semantic_search(
    query: str,
    document_id: int | None = None,
    limit: int | None = None,
) -> list[SearchResult]:
    """Run vector similarity search across READY documents."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    if limit is None:
        limit = getattr(settings, "SEARCH_RESULTS_LIMIT", 10)

    query_vector = encode_query(cleaned_query)

    qs = DocumentChunk.objects.filter(document__status=Document.Status.READY)
    if document_id is not None:
        qs = qs.filter(document_id=document_id)

    chunks = (
        qs.annotate(distance=CosineDistance("embedding", query_vector))
        .select_related("document")
        .order_by("distance")[:limit]
    )

    return [
        SearchResult(
            document_id=chunk.document_id,
            document_title=chunk.document.title,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            similarity=compute_similarity_percent(chunk.distance),
        )
        for chunk in chunks
    ]
