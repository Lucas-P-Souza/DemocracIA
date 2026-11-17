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


def _candidate() -> Candidate:
    return Candidate(
        slug="test",
        name="Test",
        party="Test Party",
        party_acronym="TP",
        pdf_filename="test.pdf",
    )


def _block(text: str, block_type: str = "paragraph", section: str = "Saúde") -> Block:
    return Block(
        candidate="test",
        page_number=3,
        section_path=section,
        block_type=block_type,  # type: ignore[arg-type]
        text=text,
    )


def test_chunk_blocks_groups_bullets_with_their_introduction() -> None:
    blocks = [
        _block("Para a atenção primária, o plano prevê:"),
        _block("- Ampliar o horário das Unidades Básicas de Saúde", "list"),
        _block("- Contratar agentes comunitários nas periferias", "list"),
        _block("- Informatizar os prontuários da rede municipal", "list"),
    ]

    chunks = chunk_blocks(blocks, _candidate())

    assert len(chunks) == 1
    assert chunks[0].chunk_type == "text"
    assert "o plano prevê" in chunks[0].text
    assert "Informatizar os prontuários" in chunks[0].text


def test_chunk_ids_do_not_depend_on_position() -> None:
    saude = _block("Ampliar o horário das Unidades Básicas de Saúde em todo o país.")
    educacao = _block("Expandir a educação em tempo integral.", section="Educação")
    seguranca = _block("Integrar as polícias estaduais.", section="Segurança")

    before = chunk_blocks([saude, educacao], _candidate())
    after = chunk_blocks([seguranca, saude, educacao], _candidate())

    assert {c.chunk_id for c in before} <= {c.chunk_id for c in after}


def test_chunk_blocks_drops_noise_and_suffixes_only_repeated_ids() -> None:
    repeated = "Fortalecer a atenção primária em todos os municípios brasileiros."
    blocks = [
        _block(repeated),
        _block("é RD\nA ad", section="Capa"),
        _block("| |\n|---|\n| a |", "table", section="Imagem"),
        _block(repeated, section="Educação"),
        _block(repeated, section="Saúde"),
    ]

    chunks = chunk_blocks(blocks, _candidate())
    ids = [c.chunk_id for c in chunks]

    assert all(c.section_path not in ("Capa", "Imagem") for c in chunks)
    assert len(ids) == len(set(ids))
    assert sum("_" in chunk_id for chunk_id in ids) == 1
