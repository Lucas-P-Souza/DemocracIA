import re
import unicodedata

FOOTNOTE_TAG_RE = re.compile(r"<sup>\s*\d{1,3}\s*</sup>", re.IGNORECASE)
INLINE_TAG_RE = re.compile(r"</?(?:sup|sub|b|i|em|strong|span|u)\b[^<>]{0,40}>", re.IGNORECASE)
BLOCK_TAG_RE = re.compile(r"<!--.*?-->|</?[a-zA-Z][a-zA-Z0-9]*\b[^<>]{0,80}>", re.DOTALL)
_LINE_BREAK_HYPHEN_RE = re.compile(r"-[ \t]*\n[ \t]*(?=[^\W\d_])")
_BULLET_RE = re.compile(r"(?m)(?:^|(?<=\s))[-\u2022\u2013\u2014*+](?=\s)")
BULLET = "\u2022"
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
# Soft hyphens and zero-width characters are invisible, so they never separate words.
INVISIBLE_CHARS_RE = re.compile("[­​‌‍⁠﻿]")
# Emphasis markers inside a word ("**sub**financiamento") are dropped instead of spaced, so
# a match cannot start after them in the middle of the word.
INTRAWORD_MARKUP_RE = re.compile(r"(?<=[^\W_])[*_`~]+(?=[^\W_])")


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

    Case, accents, quote and dash variants, Markdown emphasis, HTML tags, footnote markers,
    line-break hyphenation and whitespace around punctuation are neutralized; words, digits
    and their order are preserved. Standalone bullet markers become a shared separator and
    table cell separators stay as a barrier, so a match cannot join separate list items or
    cells into a new phrase.
    """
    dropped: set[int] = set()
    blanked: set[int] = set()
    for pattern in (
        FOOTNOTE_TAG_RE,
        INLINE_TAG_RE,
        _LINE_BREAK_HYPHEN_RE,
        INVISIBLE_CHARS_RE,
        INTRAWORD_MARKUP_RE,
    ):
        for match in pattern.finditer(text):
            dropped.update(range(match.start(), match.end()))
    for match in BLOCK_TAG_RE.finditer(text):
        if match.start() not in dropped:
            blanked.update(range(match.start(), match.end()))
    bullets = {match.start() for match in _BULLET_RE.finditer(text)}

    chars: list[str] = []
    offsets: list[int] = []
    for idx, raw in enumerate(text):
        if idx in dropped:
            continue
        source_char = " " if idx in blanked else BULLET if idx in bullets else raw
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
