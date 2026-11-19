import time

from democracia.textutils import block_starts, normalize, normalize_with_offsets


def test_normalize_basic_whitespace() -> None:
    assert normalize("  Teste   Básico  ") == "teste basico"


def test_normalize_accents_and_cedilla() -> None:
    assert normalize("ÁÉÍÓÚ áéíóú Çç ÃÕ ãõ ÂÊÎÔÛ") == "aeiou aeiou cc ao ao aeiou"


def test_normalize_line_breaks() -> None:
    assert normalize("Linha um\nLinha dois\n\nLinha três") == "linha um linha dois linha tres"


def test_normalize_hyphenation() -> None:
    assert normalize("A edu-\ncação é importante.") == "a educacao e importante."
    assert normalize("Paralelepí-\n  pedo") == "paralelepipedo"


def test_normalize_unicode_ligatures() -> None:
    assert normalize("fi") == "fi"
    assert normalize("ﬁ") == "fi"


def test_normalize_strips_html_tags() -> None:
    assert normalize("Palavra<br>outra <sup>2</sup> <mark>marca</mark>") == "palavra outra 2 marca"


def test_normalize_empty_and_none() -> None:
    assert normalize("") == ""
    assert normalize(None) == ""


def test_normalize_with_offsets_neutralizes_markup_and_spacing() -> None:
    text = "Criar o **Programa Escola nas Férias** , com “arte” – música<br>e esporte."
    normalized, offsets = normalize_with_offsets(text)

    assert normalized == 'criar o programa escola nas ferias, com "arte" - musica e esporte.'
    assert len(offsets) == len(normalized)


def test_normalize_with_offsets_maps_back_to_source_span() -> None:
    text = "Ampliar a ﬁscalização ambien-\ntal na Amazônia."
    normalized, offsets = normalize_with_offsets(text)
    needle = "fiscalizacao ambiental"
    start = normalized.index(needle)

    span = text[offsets[start] : offsets[start + len(needle) - 1] + 1]

    assert span == "ﬁscalização ambien-\ntal"


def test_normalize_with_offsets_empty() -> None:
    assert normalize_with_offsets("") == ("", [])
    assert normalize_with_offsets("  ** ") == ("", [])


def test_normalize_with_offsets_drops_invisible_and_intraword_markup() -> None:
    text = "A des\u00admilitarização e o fim do **sub**financiamento do SUS."

    assert normalize_with_offsets(text)[0] == (
        "a desmilitarizacao e o fim do subfinanciamento do sus."
    )


def test_block_starts_is_linear_on_a_heading_marker_followed_by_blank_space() -> None:
    started = time.perf_counter()
    block_starts("# " + " " * 80_000)
    block_starts("#" + " \t" * 40_000 + "\n")

    assert time.perf_counter() - started < 1.0


def test_normalize_with_offsets_is_linear_on_unclosed_html_comments() -> None:
    started = time.perf_counter()
    normalize_with_offsets("<!-- " * 16_000)

    assert time.perf_counter() - started < 1.0


def test_html_comments_are_blanked_and_headings_still_open_a_block() -> None:
    text = "Saúde<!-- image -->pública\n## Educação\nAmpliar o ensino integral."

    assert normalize_with_offsets(text)[0] == "saude publica educacao ampliar o ensino integral."
    assert block_starts(text) == [text.index("Ampliar")]
