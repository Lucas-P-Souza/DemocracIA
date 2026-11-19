from democracia.ingestion.clean import (
    collapse_whitespace,
    dehyphenate,
    inline_hyphenated_words,
    is_graphic_noise,
    normalize_unicode,
    remove_repeated_lines,
    repair_ligatures,
    strip_inline_html,
    strip_noise_lines,
    unwrap_picture_text,
)
from democracia.schemas import PageText


def test_dehyphenate() -> None:
    assert dehyphenate("This is a quality educa-\ntion.") == "This is a quality education."
    assert dehyphenate("Proper-\nName") == "Proper-\nName"


def test_collapse_whitespace() -> None:
    assert collapse_whitespace("Text    with  multiple \t spaces.") == "Text with multiple spaces."
    assert collapse_whitespace("Paragraph 1\n\n\n\nParagraph 2") == "Paragraph 1\n\nParagraph 2"


def test_normalize_unicode() -> None:
    assert normalize_unicode("Text\xa0with\u2002space.") == "Text with space."


def test_remove_repeated_lines() -> None:
    topics = ["education", "healthcare", "security", "economy", "infrastructure", "housing"]
    pages = [
        PageText(
            candidate="a",
            page_number=i,
            markdown=f"Recurring Plan Header - Page {i}\nProposal for {topic} reform.\n{i}",
            extraction_method="layout",
            char_count=100,
        )
        for i, topic in enumerate(topics, start=1)
    ]

    cleaned = remove_repeated_lines(pages)

    assert "Recurring Plan Header" not in cleaned[0].markdown
    assert "Proposal for education reform." in cleaned[0].markdown
    assert "1" not in cleaned[0].markdown.split()


def test_repair_ligatures() -> None:
    assert repair_ligatures("f** i **nanciamentos") == "financiamentos"
    assert repair_ligatures("in**f**raestrutura") == "infraestrutura"
    assert repair_ligatures("di* f *iculdades") == "dificuldades"
    assert (
        repair_ligatures("Proposta com **destaque em negrito** mantida.")
        == "Proposta com **destaque em negrito** mantida."
    )


def test_remove_repeated_lines_drops_styled_page_numbers() -> None:
    page = PageText(
        candidate="a",
        page_number=12,
        markdown="O investimento em saneamento\n\n**12**\n\n— 3 —\n\nPágina 14\n\nserá ampliado.",
        extraction_method="layout",
        char_count=80,
    )

    cleaned = remove_repeated_lines([page])[0].markdown

    assert "12" not in cleaned
    assert "— 3 —" not in cleaned
    assert "Página 14" not in cleaned
    assert "O investimento em saneamento" in cleaned
    assert "será ampliado." in cleaned


def test_repair_ligatures_keeps_separate_bold_phrases() -> None:
    assert repair_ligatures("**Saúde** e **Educação**") == "**Saúde** e **Educação**"
    assert repair_ligatures("em 4 anos** e **zerar a fila") == "em 4 anos** e **zerar a fila"


def test_dehyphenate_keeps_compounds_used_inline() -> None:
    keep = inline_hyphenated_words(["O salário-mínimo e a parceria público-privada."])

    assert dehyphenate("o salário-\nmínimo", keep) == "o salário-mínimo"
    assert dehyphenate("a educa-\nção básica", keep) == "a educação básica"


def test_unwrap_picture_text_keeps_readable_text_and_drops_noise() -> None:
    readable = (
        "<!-- Start of picture text -->\nMetas para ampliar o atendimento"
        " nas unidades básicas<br><!-- End of picture text -->"
    )
    noise = "<!-- Start of picture text -->\né RD<br>A ad<br>4 p sare<!-- End of picture text -->"

    assert "Metas para ampliar o atendimento" in unwrap_picture_text(readable)
    assert "picture text" not in unwrap_picture_text(readable)
    assert unwrap_picture_text(noise).strip() == ""


def test_is_readable_text_keeps_figure_tables_and_rejects_noise() -> None:
    from democracia.ingestion.clean import is_readable_text

    assert is_readable_text("Desindexação previdenciária e BPC R$ 455 bi Total da PEC R$ 973 bi")
    assert not is_readable_text("é RD A ad 4 p sare")


def test_is_readable_text_ignores_markdown_markers() -> None:
    from democracia.ingestion.clean import is_readable_text

    assert is_readable_text(
        "**MISSÃO RONDON**\n_Recuperação e modernização da infraestrutura brasileira_"
    )


def test_strip_inline_html_removes_highlight_marks_and_keeps_bold() -> None:
    text = "**<mark>Muito pra mostrar</mark>**\n<mark>Será promovida a integração.</mark>"
    assert strip_inline_html(text) == ("**Muito pra mostrar**\nSerá promovida a integração.")


def test_strip_inline_html_turns_table_breaks_into_spaces() -> None:
    row = "|**DIRETRIZES**<br>**PARA**<br>**O**<br>**PROGRAMA**|**BRASIL:**|"
    assert strip_inline_html(row) == "|**DIRETRIZES PARA O PROGRAMA**|**BRASIL:**|"


def test_strip_inline_html_keeps_plain_text_untouched() -> None:
    assert strip_inline_html("Receita < despesa e 3 > 2") == "Receita < despesa e 3 > 2"


def test_strip_noise_lines_drops_isolated_symbols_and_fragments() -> None:
    text = "O que nos move são os sonhos do povo brasileiro.\n\n<;\ngo\n=.\nAS\ne\nA"
    assert strip_noise_lines(text) == "O que nos move são os sonhos do povo brasileiro.\n"


def test_strip_noise_lines_keeps_numbered_items_and_short_headings() -> None:
    text = "1.\nSaúde\nSUS\n- Ampliar a atenção primária"
    assert strip_noise_lines(text) == text


def test_is_graphic_noise_flags_chart_and_ocr_fragments() -> None:
    assert is_graphic_noise("Dia\nde:\nÉ\nqu\nEL)\no%o\nA\na\nYO\nRego!\nam\ncui")
    assert is_graphic_noise("TP\nni\n. da\nE\nRi\nPartido Missão\nBrasil")
    assert is_graphic_noise("AAAAAA\nNaa\n\nAAAAAA\nAMA\nA\nél Sds\nMo.\no ENA\nko\n[ V By")
    assert is_graphic_noise("= PROJETO 3 =\n(0)\n=\n-\n=\n\n+ — e EE ===\n]\n$i\nSEA\nx”\npn")


def test_is_graphic_noise_keeps_real_proposals_with_acronyms() -> None:
    assert not is_graphic_noise(
        "Ampliar o piso da atenção primária para R$ 12 bi e integrar o SUS ao CAPS "
        "em todos os municípios com mais de 50 mil habitantes."
    )
    assert not is_graphic_noise("Fortalecer a atenção primária em todos os municípios.")
    assert not is_graphic_noise(
        "PROJETO 17\nFLORESTA VIVA - BR\nPreservar hoje,\npara um Brasil sustentável"
    )
