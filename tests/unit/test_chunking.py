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


def test_token_count_and_split_limit_are_measured_on_the_embedding_text() -> None:
    from democracia.indexing.chunking import _count_tokens
    from democracia.settings import settings

    long_section = (
        "TEMA 4 · ESTABILIZAÇÃO FISCAL > Regra fiscal e sustentabilidade da dívida pública"
    )
    sentence = "O novo arcabouço limitará o crescimento da despesa primária à variação da receita. "
    chunks = chunk_blocks([_block(sentence * 120, section=long_section)], _candidate())

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count == _count_tokens(chunk.embedding_text)
        assert chunk.token_count <= settings.chunk_max_tokens


def test_table_chunks_respect_the_limit_including_the_prefix() -> None:
    from democracia.settings import settings

    rows = "\n".join(f"| Programa {i} | Investimento em saneamento R$ {i} bi |" for i in range(200))
    table = f"| Programa | Valor |\n|---|---|\n{rows}"
    chunks = chunk_blocks([_block(table, "table", section="Infraestrutura")], _candidate())

    assert len(chunks) > 1
    assert all(c.token_count <= settings.chunk_max_tokens for c in chunks)


def test_heading_only_chunk_is_merged_into_the_first_chunk_of_its_subsection() -> None:
    blocks = [
        _block(
            "**CAPÍTULO VI INFRAESTRUTURA**\n_Recuperação e modernização da infraestrutura_",
            section="**CAPÍTULO VI INFRAESTRUTURA**",
        ),
        _block(
            "A Missão Rondon concederá rodovias e ferrovias com contratos de longo prazo, "
            "metas de manutenção e fiscalização independente, ampliando o investimento privado.",
            section="**CAPÍTULO VI INFRAESTRUTURA** > **MISSÃO RONDON**",
        ),
    ]

    chunks = chunk_blocks(blocks, _candidate())

    assert len(chunks) == 1
    assert chunks[0].section_path.endswith("**MISSÃO RONDON**")
    assert "Recuperação e modernização" in chunks[0].text
    assert "concederá rodovias" in chunks[0].text


def test_short_list_items_stay_attached_to_their_heading() -> None:
    blocks = [
        _block("Estratégia", section="Energia"),
        _block("- Segurança jurídica", "list", section="Energia"),
        _block("- Incentivos fiscais inteligentes", "list", section="Energia"),
    ]

    chunks = chunk_blocks(blocks, _candidate())

    assert len(chunks) == 1
    assert chunks[0].text.startswith("Estratégia")
    assert "- Incentivos fiscais inteligentes" in chunks[0].text


def test_chart_label_fragments_do_not_become_chunks() -> None:
    chart = "TP\nni\n. da\nE\nRi\nPartido Missão\nBrasil"
    chunks = chunk_blocks([_block(chart, section="O Futuro é Glorioso")], _candidate())
    assert chunks == []
