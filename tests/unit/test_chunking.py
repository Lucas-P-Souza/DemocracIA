from democracia.indexing.chunking import chunk_blocks
from democracia.schemas import Block, Candidate


def test_chunk_blocks() -> None:
    candidate = Candidate(
        slug="test",
        name="Test",
        party="Test Party",
        party_acronym="TP",
        pdf_filename="test.pdf",
    )
    blocks = [
        Block(
            candidate="test",
            page_number=1,
            section_path="Section 1",
            block_type="paragraph",
            text="This is a short paragraph.",
        ),
        Block(
            candidate="test",
            page_number=1,
            section_path="Section 1",
            block_type="paragraph",
            text="This is another short paragraph.",
        ),
        Block(
            candidate="test",
            page_number=2,
            section_path="Section 2",
            block_type="table",
            text="| Col 1 | Col 2 |\n|---|---|\n| A | B |",
        ),
    ]

    chunks = chunk_blocks(blocks, candidate)

    assert len(chunks) == 2
    assert chunks[0].chunk_type == "text"
    assert chunks[0].section_path == "Section 1"
    assert "short paragraph" in chunks[0].text

    assert chunks[1].chunk_type == "table"
    assert chunks[1].section_path == "Section 2"
    assert "| A | B |" in chunks[1].text
