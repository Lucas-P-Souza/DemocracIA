from democracia.textutils import normalize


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
