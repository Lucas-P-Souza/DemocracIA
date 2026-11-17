import re
import unicodedata

_TAG_RE = re.compile(r"<[^>]+>")
_LINE_BREAK_HYPHEN_RE = re.compile(r"-[ \t]*\n\s*(?=[^\W\d_])")
_CHAR_MAP = {
    "“": '"',
    "”": '"',
    "«": '"',
    "»": '"',
    "‘": "'",
    "’": "'",
    "–": "-",
    "—": "-",
    "−": "-",
}
_MARKUP_CHARS = frozenset("*_#`~|")
_CLOSING_PUNCTUATION = frozenset(",.;:!?)")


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

    Case, accents, quote and dash variants, Markdown emphasis, HTML tags, line-break
    hyphenation and whitespace around punctuation are neutralized; words, digits and
    their order are preserved, so a substring of the result is a literal quote of the source.
    """
    masked = _TAG_RE.sub(lambda m: " " * len(m.group()), text)
    dropped: set[int] = set()
    for match in _LINE_BREAK_HYPHEN_RE.finditer(masked):
        dropped.update(range(match.start(), match.end()))

    chars: list[str] = []
    offsets: list[int] = []
    for idx, raw in enumerate(masked):
        if idx in dropped:
            continue
        for composed in unicodedata.normalize("NFKC", raw).lower():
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
