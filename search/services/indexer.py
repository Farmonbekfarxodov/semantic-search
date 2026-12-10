from concurrent.futures import Future, ThreadPoolExecutor
import logging

from django.db import close_old_connections, connection, transaction

from search.models import Document, DocumentChunk
from search.services.chunker import chunk_pages
from search.services.embeddings import encode_passages
from search.services.pdf_parser import EmptyPDFTextError, extract_pdf_pages

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-indexer")


def process_document(document_id: int) -> None:
    """Parse, chunk, embed, and store vectors for a single Document."""
    if not connection.in_atomic_block:
        close_old_connections()
    try:
        doc = Document.objects.filter(pk=document_id).first()
        if doc is None:
            return

        doc.status = Document.Status.PROCESSING
        doc.error_message = ""
        doc.save(update_fields=["status", "error_message", "updated_at"])

        parsed = extract_pdf_pages(doc.file.path)
        chunks = chunk_pages(parsed.pages)
        if not chunks:
            raise EmptyPDFTextError(
                "PDF ichidan matn ajratib bo'lmadi — ehtimol skaner qilingan rasm-PDF"
            )

        vectors = encode_passages([chunk.content for chunk in chunks])

        # Re-check existence in case the document was deleted while processing
        if not Document.objects.filter(pk=document_id).exists():
            return

        with transaction.atomic():
            DocumentChunk.objects.filter(document_id=document_id).delete()
            chunk_objects = [
                DocumentChunk(
                    document_id=document_id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            DocumentChunk.objects.bulk_create(chunk_objects, batch_size=100)

            Document.objects.filter(pk=document_id).update(
                page_count=parsed.page_count,
                chunk_count=len(chunk_objects),
                status=Document.Status.READY,
                error_message="",
            )
    except EmptyPDFTextError as exc:
        logger.warning("Document %s failed validation: %s", document_id, exc)
        Document.objects.filter(pk=document_id).update(
            status=Document.Status.FAILED,
            error_message=str(exc),
        )
    except Exception as exc:
        logger.exception("Document %s indexing failed", document_id)
        Document.objects.filter(pk=document_id).update(
            status=Document.Status.FAILED,
            error_message=f"Indekslashda xatolik yuz berdi: {exc}",
        )
    finally:
        if not connection.in_atomic_block:
            close_old_connections()


def submit_document_for_indexing(document_id: int) -> Future:
    """Queue a document for sequential background indexing."""
    return _executor.submit(process_document, document_id)
