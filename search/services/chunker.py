from dataclasses import dataclass

from django.conf import settings

from search.services.pdf_parser import ParsedPage


@dataclass(frozen=True)
class TextChunk:
    page_number: int
    chunk_index: int
    content: str


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
    min_chunk_words: int | None = None,
) -> list[str]:
    """Split a single page's normalized text into overlapping word chunks."""
    if chunk_size is None:
        chunk_size = getattr(settings, "CHUNK_SIZE_WORDS", 180)
    if overlap is None:
        overlap = getattr(settings, "CHUNK_OVERLAP_WORDS", 35)
    if min_chunk_words is None:
        min_chunk_words = getattr(settings, "MIN_CHUNK_WORDS", 15)

    if chunk_size <= 0:
        raise ValueError("chunk_size musbat bo'lishi kerak")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 0 dan chunk_size gacha bo'lishi kerak")

    words = text.split()
    total_words = len(words)
    if total_words == 0:
        return []

    if total_words <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - overlap
    windows: list[tuple[int, int]] = []
    start = 0

    while start < total_words:
        end = min(start + chunk_size, total_words)
        windows.append((start, end))
        if end >= total_words:
            break
        start += step

    if len(windows) > 1:
        last_start, last_end = windows[-1]
        if (last_end - last_start) < min_chunk_words:
            prev_start, _ = windows[-2]
            windows[-2] = (prev_start, last_end)
            windows.pop()

    return [" ".join(words[s:e]) for s, e in windows]


def chunk_pages(
    pages: list[ParsedPage],
    chunk_size: int | None = None,
    overlap: int | None = None,
    min_chunk_words: int | None = None,
) -> list[TextChunk]:
    """Chunk each PDF page independently so page numbers remain exact."""
    chunks: list[TextChunk] = []
    for page in pages:
        page_chunks = chunk_text(
            page.text,
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_words=min_chunk_words,
        )
        for idx, content in enumerate(page_chunks, start=1):
            chunks.append(
                TextChunk(
                    page_number=page.page_number,
                    chunk_index=idx,
                    content=content,
                )
            )
    return chunks
