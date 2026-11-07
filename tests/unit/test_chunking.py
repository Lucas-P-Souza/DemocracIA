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


def test_chunk_blocks_preserves_short_tables_and_merges_short_lists() -> None:
    from democracia.indexing.chunking import _split_table

    candidate = Candidate(
        slug="test",
        name="Test",
        party="Test Party",
        party_acronym="TP",
        pdf_filename="test.pdf",
    )

    short_table_block = Block(
        candidate="test",
        page_number=1,
        section_path="Section T",
        block_type="table",
        text="| Only Header |\n| Only Value |",
    )
    chunks = _split_table(short_table_block, candidate, max_tokens=100)
    assert len(chunks) == 1
    assert "Only Value" in chunks[0].text

    list_blocks = [
        Block(
            candidate="test",
            page_number=2,
            section_path="Section L",
            block_type="list",
            text="- First short bullet point",
        ),
        Block(
            candidate="test",
            page_number=2,
            section_path="Section L",
            block_type="list",
            text="- Second short bullet point",
        ),
    ]

    list_chunks = chunk_blocks(list_blocks, candidate)
    assert len(list_chunks) == 1
    assert "- First short bullet point" in list_chunks[0].text
    assert "- Second short bullet point" in list_chunks[0].text
