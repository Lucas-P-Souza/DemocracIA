import re
import unicodedata

_INLINE_TAG_RE = re.compile(r"</?(?:sup|sub|b|i|em|strong|span|u)\b[^<>]{0,40}>", re.IGNORECASE)
_BLOCK_TAG_RE = re.compile(r"<!--.*?-->|</?[a-zA-Z][a-zA-Z0-9]*\b[^<>]{0,80}>", re.DOTALL)
_LINE_BREAK_HYPHEN_RE = re.compile(r"-[ \t]*\n[ \t]*(?=[^\W\d_])")
_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:[-\u2022\u2013\u2014*+]|\d{1,2}[.)])[ \t]+")
_CHAR_MAP = {
    "\u201c": '"',
    "\u201d": '"',
    "\u00ab": '"',
    "\u00bb": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00b0": "o",
}
_MARKUP_CHARS = frozenset("*_#`~")
_CLOSING_PUNCTUATION = frozenset(",.;:!?)%")


def normalize(text: str | None) -> str:
    """Apply NFKC normalization, lowercase, strip accents, dehyphenate, and collapse whitespace."""
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"-\s*\n\s*([a-z])", r"\1", text)
    text = re.sub(r"[*_#`~|]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Normalize text for literal matching and map each output character to its source index.

    Case, accents, quote and dash variants, Markdown emphasis, list markers, HTML tags,
    line-break hyphenation and whitespace around punctuation are neutralized; words, digits
    and their order are preserved. Table cell separators are kept as a barrier character so
    a match cannot join text from different cells.
    """
    dropped: set[int] = set()
    blanked: set[int] = set()
    for match in _INLINE_TAG_RE.finditer(text):
        dropped.update(range(match.start(), match.end()))
    for match in _BLOCK_TAG_RE.finditer(text):
        if match.start() not in dropped:
            blanked.update(range(match.start(), match.end()))
    for pattern in (_LINE_BREAK_HYPHEN_RE, _LIST_MARKER_RE):
        for match in pattern.finditer(text):
            dropped.update(range(match.start(), match.end()))

    chars: list[str] = []
    offsets: list[int] = []
    for idx, raw in enumerate(text):
        if idx in dropped:
            continue
        source_char = " " if idx in blanked else raw
        for composed in unicodedata.normalize("NFKC", source_char).lower():
            composed = _CHAR_MAP.get(composed, composed)
            for base in unicodedata.normalize("NFD", composed):
                if unicodedata.category(base) == "Mn":
                    continue
                if base in _MARKUP_CHARS or base.isspace():
                    base = " "
                if base == " " and (not chars or chars[-1] in (" ", "(")):
                    continue
                if base in _CLOSING_PUNCTUATION and chars and chars[-1] == " ":
                    chars.pop()
                    offsets.pop()
                chars.append(base)
                offsets.append(idx)

    if chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets
