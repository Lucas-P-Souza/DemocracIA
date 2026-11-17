from democracia.ingestion.structure import structure_pages
from democracia.schemas import PageText


def test_structure_markdown_headers() -> None:
    md = """# Main Title
This is a paragraph.

## Subtitle
- Item 1
- Item 2

| Column 1 | Column 2 |
| -------- | -------- |
| Value 1  | Value 2  |
"""
    pages = [
        PageText(
            candidate="test",
            page_number=1,
            markdown=md,
            extraction_method="layout",
            char_count=100,
        )
    ]
    blocks = structure_pages(pages)

    assert len(blocks) == 3
    assert blocks[0].block_type == "paragraph"
    assert blocks[0].section_path == "Main Title"
    assert "This is a paragraph" in blocks[0].text

    assert blocks[1].block_type == "list"
    assert blocks[1].section_path == "Main Title > Subtitle"
    assert "- Item 1" in blocks[1].text

    assert blocks[2].block_type == "table"
    assert blocks[2].section_path == "Main Title > Subtitle"
    assert "| Column 1" in blocks[2].text


def test_heuristic_headers() -> None:
    md = """
THIS IS A HEURISTIC TITLE
Text right below.

Another Heuristic Title:
More text.
"""
    pages = [
        PageText(
            candidate="test",
            page_number=1,
            markdown=md,
            extraction_method="layout",
            char_count=100,
        )
    ]
    blocks = structure_pages(pages)

    assert len(blocks) == 2
    assert blocks[0].section_path == "THIS IS A HEURISTIC TITLE"
    assert "Text right below." in blocks[0].text

    assert blocks[1].section_path == "Another Heuristic Title"
    assert "More text." in blocks[1].text


def test_top_level_theme_headers_reset_hierarchy() -> None:
    md = """# **SUMÁRIO**
TOC content.

### **TEMA 1 · INTRODUÇÃO**
Text under Tema 1.

## **Diagnóstico**
Diagnóstico text.

**TEMA 2 · GOVERNAR UM PAÍS DIVIDIDO**
Text under Tema 2.
"""
    pages = [
        PageText(
            candidate="test",
            page_number=1,
            markdown=md,
            extraction_method="layout",
            char_count=150,
        )
    ]
    blocks = structure_pages(pages)

    paths = [b.section_path for b in blocks]
    assert paths[0] == "**SUMÁRIO**"
    assert paths[1] == "**TEMA 1 · INTRODUÇÃO**"
    assert paths[2] == "**TEMA 1 · INTRODUÇÃO** > **Diagnóstico**"
    assert paths[3] == "**TEMA 2 · GOVERNAR UM PAÍS DIVIDIDO**"


def test_accented_indice_cleared_on_next_section() -> None:
    md = """# Índice
Sumário de conteúdo.

## **COMPROMISSO COM O PROJETO DE NAÇÃO**
Texto de diretrizes fundamentais.
"""
    pages = [
        PageText(
            candidate="lula",
            page_number=1,
            markdown=md,
            extraction_method="layout",
            char_count=100,
        )
    ]
    blocks = structure_pages(pages)

    assert len(blocks) == 2
    assert blocks[0].section_path == "Índice"
    assert blocks[1].section_path == "**COMPROMISSO COM O PROJETO DE NAÇÃO**"


def test_sentence_headings_stay_in_body_and_headings_prefix_first_block() -> None:
    page = PageText(
        candidate="zema",
        page_number=5,
        markdown=(
            "## Segurança Pública\n\n"
            "###### **Classificar as facções criminosas como organizações terroristas:**\n"
            "Medida para endurecer o combate ao crime organizado.\n\n"
            "- Item com detalhe\n\n"
            "Texto em prosa depois da lista."
        ),
        extraction_method="layout",
        char_count=200,
    )

    blocks = structure_pages([page])

    assert all(b.section_path == "Segurança Pública" for b in blocks)
    assert blocks[0].text.startswith("Segurança Pública\n")
    assert "Classificar as facções criminosas" in blocks[0].text
    assert blocks[-1].block_type == "paragraph"
    assert blocks[-1].text == "Texto em prosa depois da lista."
