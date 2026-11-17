from democracia.ingestion.clean import (
    collapse_whitespace,
    dehyphenate,
    inline_hyphenated_words,
    normalize_unicode,
    remove_repeated_lines,
    repair_ligatures,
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
