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


def _page(markdown: str, page_number: int = 1) -> PageText:
    return PageText(
        candidate="c",
        page_number=page_number,
        markdown=markdown,
        extraction_method="layout",
        char_count=len(markdown),
    )


def test_consecutive_same_level_headings_are_combined() -> None:
    blocks = structure_pages(
        [_page("## PESSOAS COM DEFICIÊNCIA OU\n## DOENÇAS RARAS\nAmpliar o diagnóstico precoce.")]
    )

    assert blocks[0].section_path == "PESSOAS COM DEFICIÊNCIA OU DOENÇAS RARAS"
    assert blocks[0].text.startswith("PESSOAS COM DEFICIÊNCIA OU DOENÇAS RARAS\n")


def test_heading_is_not_prefixed_to_tables_and_waits_for_text() -> None:
    blocks = structure_pages(
        [
            _page(
                "## Metas Fiscais\n| Ano | Meta |\n|---|---|\n| 2027 | 0,5% |\n\nTexto explicativo."
            )
        ]
    )

    assert blocks[0].block_type == "table"
    assert blocks[0].text.startswith("| Ano")
    assert blocks[1].text == "Metas Fiscais\nTexto explicativo."


def test_heading_after_table_is_not_merged_with_previous_heading() -> None:
    blocks = structure_pages(
        [_page("## Saúde\n| A | B |\n|---|---|\n| 1 | 2 |\n\n## Educação\nCreches.")]
    )

    assert blocks[-1].section_path == "Educação"


def test_inferred_headings_do_not_become_parents_of_markdown_headings() -> None:
    blocks = structure_pages(
        [_page("## Saúde\nNa saúde, a prioridade será:\nFilas menores.\n\n## Educação\nCreches.")]
    )

    assert blocks[-1].section_path == "Educação"
    assert all("prioridade será" not in b.section_path for b in blocks)


def test_heading_joins_are_limited_and_not_duplicated() -> None:
    blocks = structure_pages(
        [
            _page(
                "# CAPÍTULO I\n## UM REMÉDIO AMARGO\n## AJUSTE FISCAL\nTexto do capítulo.\n\n"
                "## Saúde Pública e Valorização\n## Educação Básica\nCreches."
            ),
            _page("## TÍTULO QUE TERMINA EM DE\nMais texto.", page_number=2),
        ]
    )

    first = blocks[0].text.split("\n")
    assert first[0] == "CAPÍTULO I"
    assert first.count("UM REMÉDIO AMARGO") + first.count("UM REMÉDIO AMARGO AJUSTE FISCAL") == 1
    assert blocks[1].section_path == "CAPÍTULO I > Educação Básica"
    assert blocks[2].section_path == "CAPÍTULO I > TÍTULO QUE TERMINA EM DE"


def test_table_rows_are_never_inferred_headings() -> None:
    blocks = structure_pages([_page("|SEGURANÇA PÚBLICA|05|\n|EDUCAÇÃO|12|")])

    assert blocks[0].block_type == "table"
    assert blocks[0].section_path == ""


def _page(markdown: str, page_number: int = 3):
    return PageText(
        candidate="test",
        page_number=page_number,
        markdown=markdown,
        extraction_method="layout",
        char_count=len(markdown),
    )


def test_table_of_contents_rows_with_dot_leaders_are_dropped() -> None:
    md = (
        "# **SUMÁRIO**\n\n"
        "|Armazenamento de safras .......................... 31, 53|\n"
        "|---|\n"
        "|Cadastro ambiental rural ................................... 55|\n"
        "|Combustíveis .......................................... 53|\n\n"
        "# **EDUCAÇÃO**\n\n"
        "|Alfabetização (método fônico) ......................... 35|\n"
        "|---|\n"
        "|Altas habilidades .................................... 35|\n"
    )
    assert structure_pages([_page(md)]) == []


def test_bold_table_of_contents_with_break_tags_is_dropped() -> None:
    md = (
        "# SUMÁRIO\n\n"
        "|**CARTA DE COMPROMISSO ........................ 2**<br>**SUMÁRIO ........ 3**|\n"
        "|---|\n"
        "|**PROJETO 16 - PETRA BR**<br>**................................ 178**|\n"
    )
    assert structure_pages([_page(md)]) == []


def test_index_table_with_numbered_rows_is_dropped() -> None:
    md = (
        "# ÍNDICE\n\n"
        "|**01**|Imposto Único de 3,5%|**4**|\n"
        "|---|---|---|\n"
        "|**02**|iPhone para Todo Brasileiro|**7**|\n"
        "|**03**|Zerar a Fila do SUS|**9**|\n"
    )
    assert structure_pages([_page(md)]) == []


def test_dot_leader_lines_outside_tables_are_dropped() -> None:
    md = "**IDOSOS**\nEnergia ....................................................... 55\n"
    assert structure_pages([_page(md)]) == []


def test_executive_summary_heading_and_content_are_kept() -> None:
    md = (
        "**TEMA 4 · ESTABILIZAÇÃO FISCAL**\n"
        "**Sumário executivo**\n"
        "A estabilização fiscal será o ponto de partida para reduzir juros e recuperar "
        "o investimento público e privado.\n"
    )
    blocks = structure_pages([_page(md)])
    assert len(blocks) == 1
    assert "Sumário executivo" in blocks[0].text
    assert "estabilização fiscal" in blocks[0].text


def test_data_table_with_numeric_columns_is_kept() -> None:
    md = (
        "|Componente|Valor anual|\n"
        "|---|---|\n"
        "|Tributos federais substituídos|− R$ 1.562 bi|\n"
        "|Receita estimada do imposto único|R$ 1.610 bi|\n"
    )
    blocks = structure_pages([_page(md)])
    assert [b.block_type for b in blocks] == ["table"]


def test_graphic_noise_blocks_are_dropped_but_real_sentence_survives() -> None:
    md = "O que nos move são os sonhos do povo brasileiro.\n<;\ngo\n=.\nAS\ne\nA\n"
    blocks = structure_pages([_page(md)])
    assert len(blocks) == 1
    assert blocks[0].text == "O que nos move são os sonhos do povo brasileiro."


def test_pure_chart_label_block_is_dropped() -> None:
    md = "Dia\nde:\nÉ\nqu\nEL)\no%o\nA\na\nYO\nRego!\nam\ncui\n"
    assert structure_pages([_page(md)]) == []
