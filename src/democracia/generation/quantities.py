"""Quantities and numbered identifiers stated in PT-BR text, for comparing a claim to its source."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Context, Decimal, InvalidOperation, localcontext

from democracia.textutils import normalize_with_offsets

# Longer digit strings are not read as figures: Decimal arithmetic rounds them to the context
# precision, which would make different numbers compare equal.
MAX_DIGITS = 24
_CONTEXT = Context(prec=3 * MAX_DIGITS)
_CHUNK_ID_RE = re.compile(r"\b[0-9a-f]{16}(?:_\d+)?\b")
# Prefixes of Brazilian legal and infrastructure identifiers. With these, a space, slash or
# "nº" before the number still forms an identifier ("BR 364", "PL nº 2630"); any other word
# needs a hyphen or no separator at all ("COVID-19", "G20").
_KNOWN_PREFIXES = ("adpf", "adi", "br", "ec", "lc", "mp", "nr", "ods", "pec", "plp", "pl")
_SPELLED_PREFIXES = {
    "projeto de lei complementar": "plp",
    "projeto de lei": "pl",
    "lei complementar": "lc",
    "proposta de emenda a constituicao": "pec",
    "proposta de emenda constitucional": "pec",
    "emenda constitucional": "ec",
    "medida provisoria": "mp",
}
_PREFIX_PATTERN = "|".join([*_SPELLED_PREFIXES, *_KNOWN_PREFIXES])
_IDENTIFIER_RE = re.compile(
    rf"(?<![a-z0-9])(?:(?P<known>{_PREFIX_PATTERN})[\s/._-]*(?:no?\.?\s*)?"
    r"(?P<known_number>\d{1,3}(?:\.\d{3})+|\d+)"
    r"|(?P<word>[a-z]+)-?(?P<number>\d+[a-z0-9]*)"
    r"|(?P<ratio>\d+x\d+))(?![a-z0-9])"
)
_TOKEN_RE = re.compile(r"(?<![a-z0-9])(?<![a-z]-)(?<!\d[.,])\d+(?:[.,]\d+)*|[a-z]+")
# Words whose numbered form is the usual name of the same thing, so a source naming only the
# word supports the numbered form.
_NAMED_IDENTIFIERS = {"covid19": "covid"}

_SCALES = {
    "mil": Decimal(1_000),
    "milhao": Decimal(1_000_000),
    "milhoes": Decimal(1_000_000),
    "bilhao": Decimal(1_000_000_000),
    "bilhoes": Decimal(1_000_000_000),
    "trilhao": Decimal(1_000_000_000_000),
    "trilhoes": Decimal(1_000_000_000_000),
    "mi": Decimal(1_000_000),
    "bi": Decimal(1_000_000_000),
    "tri": Decimal(1_000_000_000_000),
}
_ONE = frozenset({"um", "uma"})
_NUMBER_WORDS = {
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
    "dez": 10,
    "onze": 11,
    "doze": 12,
    "treze": 13,
    "quatorze": 14,
    "catorze": 14,
    "quinze": 15,
    "dezesseis": 16,
    "dezessete": 17,
    "dezoito": 18,
    "dezenove": 19,
    "vinte": 20,
    "trinta": 30,
    "quarenta": 40,
    "cinquenta": 50,
    "sessenta": 60,
    "setenta": 70,
    "oitenta": 80,
    "noventa": 90,
    "cem": 100,
    "cento": 100,
    "duzentos": 200,
    "duzentas": 200,
    "trezentos": 300,
    "trezentas": 300,
    "quatrocentos": 400,
    "quatrocentas": 400,
    "quinhentos": 500,
    "quinhentas": 500,
    "seiscentos": 600,
    "seiscentas": 600,
    "setecentos": 700,
    "setecentas": 700,
    "oitocentos": 800,
    "oitocentas": 800,
    "novecentos": 900,
    "novecentas": 900,
}
_DOUBLE = frozenset({Decimal(2)})
_TRIPLE = frozenset({Decimal(3)})
# "Pela metade" and "50%" state the same cut, so each reads as either value.
_HALF = frozenset({Decimal("0.5"), Decimal(50)})
_MULTIPLIERS = {
    **dict.fromkeys(
        (
            "dobro",
            "dobrar",
            "dobrara",
            "dobraremos",
            "dobrando",
            "duplicar",
            "duplicacao",
            "duplicara",
            "duplicaremos",
            "duplicando",
        ),
        _DOUBLE,
    ),
    **dict.fromkeys(
        ("triplo", "triplicar", "triplicacao", "triplicara", "triplicaremos", "triplicando"),
        _TRIPLE,
    ),
    "metade": _HALF,
}
_ROMAN_RE = re.compile(r"x{0,3}(?:ix|iv|v?i{0,3})")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10}
# A single-letter numeral ("Fase I") only counts after a word that is usually numbered.
_ROMAN_CONTEXT = frozenset(
    {"fase", "etapa", "plano", "programa", "inciso", "capitulo", "titulo", "seculo", "eixo"}
)


@dataclass
class Figures:
    """Quantities and identifiers found in a text.

    Each quantity is the set of values it may stand for: one value for "1,5%", two for an
    ambiguous form such as "1,500" (1.5 or 1500) or "pela metade" (0.5 or 50).
    """

    quantities: list[frozenset[Decimal]] = field(default_factory=list)
    identifiers: set[str] = field(default_factory=set)
    words: set[str] = field(default_factory=set)

    def values(self) -> set[Decimal]:
        return set().union(*self.quantities)


def _parse_number(token: str) -> frozenset[Decimal]:
    """Parse a PT-BR numeral: '.' groups thousands, ',' marks decimals ("1.500,5").

    "1,500" is read as both 1.5 and 1500, since sources also write thousands with a comma.
    """
    if re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", token):
        candidates = [token.replace(",", "")]
    elif re.fullmatch(r"\d{1,3},\d{3}", token):
        candidates = [token.replace(",", "."), token.replace(",", "")]
    elif "," in token:
        integer, _, fraction = token.rpartition(",")
        candidates = [f"{integer.replace('.', '')}.{fraction}"]
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        candidates = [token.replace(".", "")]
    else:
        candidates = [token]
    if sum(c.isdigit() for c in token) > MAX_DIGITS:
        return frozenset()
    values: set[Decimal] = set()
    for candidate in candidates:
        try:
            values.add(Decimal(candidate).normalize(_CONTEXT))
        except InvalidOperation:
            continue
    return frozenset(values)


def _roman_value(token: str) -> int:
    values = [_ROMAN_VALUES[c] for c in token]
    return sum(-v if i + 1 < len(values) and v < values[i + 1] else v for i, v in enumerate(values))


def _identifier_key(match: re.Match[str]) -> str:
    if match.group("known"):
        prefix = _SPELLED_PREFIXES.get(match.group("known"), match.group("known"))
        return prefix + match.group("known_number").replace(".", "")
    if match.group("word"):
        return match.group("word") + match.group("number")
    return match.group("ratio")


class _Reader:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens

    def word_value(self, idx: int) -> int | None:
        if idx >= len(self.tokens):
            return None
        return _NUMBER_WORDS.get(self.tokens[idx])

    def read(self, idx: int, first: Decimal) -> tuple[Decimal, int]:
        """Combine a numeral with the scale and "e" parts that follow it.

        "dois mil e quinhentos" -> 2500, "1 milhão e 500 mil" -> 1500000. A part after "e" is
        added only when smaller than what precedes it, so "entre 10 e 20" stays two numbers.
        """
        total, current, bound = Decimal(0), first, first
        after_scale = False
        idx += 1
        while idx < len(self.tokens):
            token = self.tokens[idx]
            scale = _SCALES.get(token)
            if scale is not None:
                if scale == 1_000:
                    current = (current or 1) * scale
                    bound = current
                else:
                    total += (current or 1) * scale
                    current, bound = Decimal(0), scale
                after_scale = True
                idx += 1
                continue
            if token != "e" or idx + 1 >= len(self.tokens):
                break
            following = self.tokens[idx + 1]
            if following[0].isdigit() and after_scale:
                part = min(_parse_number(following), default=None)
            else:
                word = self.word_value(idx + 1)
                part = Decimal(word) if word is not None else None
            if part is None or part >= bound:
                break
            current += part
            bound = part
            after_scale = False
            idx += 2
        return (total + current).normalize(_CONTEXT), idx


def extract_figures(text: str) -> Figures:
    """Quantities, numbered identifiers and plain words stated in a text.

    A numeral followed by a scale word ("10 mil", "1,5 bi", "um milhão") yields the scaled
    value only, so a statement cannot drop the scale. Spelled-out numbers ("duzentas e
    cinquenta mil"), multipliers ("dobrar", "pela metade") and uppercase Roman numerals
    ("Fase II") are quantities too. Identifiers ("BR-364", "BR 364", "6x1") are keyed without
    separators, and their digits are not counted as quantities.
    """
    with localcontext(_CONTEXT):
        return _extract_figures(text)


def _extract_figures(text: str) -> Figures:
    source = _CHUNK_ID_RE.sub(" ", text)
    normalized, offsets = normalize_with_offsets(source)
    figures = Figures()
    masked = list(normalized)
    for match in _IDENTIFIER_RE.finditer(normalized):
        figures.identifiers.add(_identifier_key(match))
        masked[match.start() : match.end()] = " " * (match.end() - match.start())
    matches = list(_TOKEN_RE.finditer("".join(masked)))
    tokens = [match.group() for match in matches]
    figures.words = {token for token in tokens if token.isalpha()}
    reader = _Reader(tokens)

    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        upcoming = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if token[0].isdigit():
            values = _parse_number(token)
            if len(values) == 1:
                value, idx = reader.read(idx, next(iter(values)))
                figures.quantities.append(frozenset({value}))
            else:
                figures.quantities.append(values)
                idx += 1
            continue
        if token in _MULTIPLIERS:
            figures.quantities.append(_MULTIPLIERS[token])
        elif _is_roman(token, idx, matches, tokens, source, offsets):
            figures.quantities.append(frozenset({Decimal(_roman_value(token))}))
        elif token == "mil" or (
            token in _NUMBER_WORDS and (token not in _ONE or upcoming in _SCALES)
        ):
            first = Decimal(1_000) if token == "mil" else Decimal(_NUMBER_WORDS[token])
            value, idx = reader.read(idx, first)
            figures.quantities.append(frozenset({value}))
            continue
        idx += 1
    return figures


def _is_roman(
    token: str,
    idx: int,
    matches: list[re.Match[str]],
    tokens: list[str],
    source: str,
    offsets: list[int],
) -> bool:
    if not token or not _ROMAN_RE.fullmatch(token):
        return False
    match = matches[idx]
    if not all(source[offsets[pos]].isupper() for pos in range(match.start(), match.end())):
        return False
    return len(token) > 1 or (idx > 0 and tokens[idx - 1] in _ROMAN_CONTEXT)


def identifier_supported(identifier: str, evidence: Figures) -> bool:
    """An identifier must appear in the evidence as is; a bare word ("PL", "BR") is not enough,
    except for names whose numbered form is the usual one ("Covid" for "COVID-19")."""
    if identifier in evidence.identifiers:
        return True
    named = _NAMED_IDENTIFIERS.get(identifier)
    return named is not None and named in evidence.words
