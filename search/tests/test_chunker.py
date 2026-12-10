from search.services.chunker import chunk_pages, chunk_text
from search.services.pdf_parser import ParsedPage


def test_chunk_text_sliding_window_overlap():
    words = [f"soz{i}" for i in range(1, 231)]
    text = " ".join(words)

    chunks = chunk_text(text, chunk_size=180, overlap=35, min_chunk_words=15)
    assert len(chunks) == 2

    first_words = chunks[0].split()
    second_words = chunks[1].split()
    assert len(first_words) == 180
    # Overlap of 35 words means chunk 2 starts at index 180 - 35 = 145
    assert first_words[-35:] == second_words[:35]
    assert second_words[-1] == "soz230"


def test_chunk_text_merges_short_trailing_chunk():
    # chunk_size=20, overlap=5 -> step=15; 25 words gives [0:20] and [15:25] (10 words < 15)
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_text(" ".join(words), chunk_size=20, overlap=5, min_chunk_words=15)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 25


def test_chunk_pages_preserves_exact_page_numbers():
    pages = [
        ParsedPage(page_number=1, text=" ".join(f"p1w{i}" for i in range(200))),
        ParsedPage(page_number=3, text="Uchinchi sahifa matni qisqa."),
    ]
    chunks = chunk_pages(pages, chunk_size=180, overlap=35, min_chunk_words=15)

    p1_chunks = [c for c in chunks if c.page_number == 1]
    p3_chunks = [c for c in chunks if c.page_number == 3]

    assert len(p1_chunks) == 2
    assert [c.chunk_index for c in p1_chunks] == [1, 2]
    assert len(p3_chunks) == 1
    assert p3_chunks[0].chunk_index == 1
    assert "p1w" not in p3_chunks[0].content
