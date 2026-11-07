from democracia.ingestion.clean import (
    collapse_whitespace,
    dehyphenate,
    normalize_unicode,
    remove_repeated_lines,
    repair_ligatures,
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
