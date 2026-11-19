import re
import unicodedata
from collections import Counter

from democracia.schemas import PageText

_LETTERS = "a-zA-ZáéíóúâêôãõçàÁÉÍÓÚÂÊÔÃÕÇÀ"
_PICTURE_TEXT_RE = re.compile(
    r"<!--\s*Start of picture text\s*-->(.*?)<!--\s*End of picture text\s*-->",
    re.DOTALL | re.IGNORECASE,
)
_PAGE_NUMBER_RE = re.compile(r"(?:p[áa]g(?:ina)?\.?\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?", re.IGNORECASE)
_WORD_RE = re.compile(rf"[{_LETTERS}]+")
_SCALE_ABBREVIATIONS = frozenset({"mil", "tri"})
_VOWELS = frozenset("aeiouáéíóúâêôãõàAEIOUÁÉÍÓÚÂÊÔÃÕÀ")


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\xa0\u2002-\u200a\u202f\u205f\u3000]", " ", text)


def inline_hyphenated_words(texts: list[str]) -> frozenset[str]:
    """Collect lowercase hyphenated words that appear within a line somewhere in the document."""
    pattern = re.compile(rf"(?<![{_LETTERS}-])[{_LETTERS}]+(?:-[{_LETTERS}]+)+(?![{_LETTERS}-])")
    return frozenset(m.group().lower() for text in texts for m in pattern.finditer(text))


def dehyphenate(text: str, keep: frozenset[str] = frozenset()) -> str:
    """Join words split across lines unless the hyphenated form is used inline elsewhere.

    Line-end hyphens are ambiguous between syllable breaks ("educa-ção") and real compounds
    or enclitics ("salário-mínimo", "tornou-se"); the document's own inline usage decides.
    """

    def _join(match: re.Match[str]) -> str:
        head, tail = match.group(1), match.group(2)
        if f"{head}-{tail}".lower() in keep:
            return f"{head}-{tail}"
        return f"{head}{tail}"

    return re.sub(
        rf"([{_LETTERS}]+)-[ \t]*\n\s*([a-záéíóúâêôãõç][{_LETTERS}]*)",
        _join,
        text,
    )


_SHORT_WORDS = frozenset("e o a é à ou em de da do no na os as ao se um me te lo la já só".split())


def repair_ligatures(text: str) -> str:
    """Rejoin words split by emphasis markers around a one- or two-letter fragment.

    PDF fonts often render ligatures ("fi", "ff") as separately styled glyphs, which the
    extractor emits as "f** i **nanciamentos". A spaced fragment that is a word on its own
    ("**Saúde** e **Educação**") is real formatting and stays untouched.
    """
    pattern = rf"([{_LETTERS}])\*{{1,2}}( ?)([{_LETTERS}]{{1,2}})( ?)\*{{1,2}}([{_LETTERS}])"

    def _join(match: re.Match[str]) -> str:
        spaced = bool(match.group(2) or match.group(4))
        if spaced and match.group(3).lower() in _SHORT_WORDS:
            return match.group(0)
        return f"{match.group(1)}{match.group(3)}{match.group(5)}"

    return re.sub(pattern, _join, text)


def collapse_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_readable_text(text: str, min_words: int = 4, min_ratio: float = 0.6) -> bool:
    """Heuristic check that OCR or picture text is language rather than recognition noise.

    Numeric and currency tokens are neutral, so figure-heavy tables ("R$ 973 bi") are kept
    as long as their labels are real words.
    """
    tokens = [t.strip(".,;:!?()\"'*_~") for t in re.split(r"\s+", text)]
    textual = [
        t
        for t in tokens
        if len(t) >= 3 and not re.search(r"\d|R\$|%", t) and t.lower() not in _SCALE_ABBREVIATIONS
    ]
    if not textual:
        return False
    wordlike = [
        t
        for t in textual
        if (match := _WORD_RE.fullmatch(t))
        and len(match.group()) >= 3
        and any(c in _VOWELS for c in match.group())
    ]
    return len(wordlike) >= min_words and len(wordlike) / len(textual) >= min_ratio


_MARK_TAG_RE = re.compile(r"</?mark\b[^>]*>", re.IGNORECASE)
_BREAK_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_ADJACENT_BOLD_RE = re.compile(r"\*\*[ \t]+\*\*")
_NUMBERED_MARKER_RE = re.compile(r"\d{1,3}[.)]")
_NEUTRAL_SHORT_TOKENS = _SHORT_WORDS | {"bi", "mi", "tri", "mil", "r$"}
_NOISE_MIN_TOKENS = 6
_NOISE_JUNK_RATIO = 0.3


def strip_inline_html(text: str) -> str:
    """Remove highlight tags and turn line-break tags into separators.

    Breaks inside table rows become spaces so a cell stays on one line; elsewhere they
    become newlines. Bold runs split only by a break are rejoined ("**A**<br>**B**").
    """
    lines = []
    for line in _MARK_TAG_RE.sub("", text).split("\n"):
        separator = " " if line.lstrip().startswith("|") else "\n"
        lines.append(_BREAK_TAG_RE.sub(separator, line))
    return _ADJACENT_BOLD_RE.sub(" ", "\n".join(lines))


def strip_noise_lines(text: str) -> str:
    """Drop lines made of isolated symbols or one- and two-character fragments.

    Chart and illustration text comes out of extraction as stray glyphs on their own lines.
    Table rows, numbered markers ("1.") and blank lines are preserved.
    """
    kept = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("|") or _NUMBERED_MARKER_RE.fullmatch(stripped):
            kept.append(line)
        elif sum(c.isalnum() for c in stripped) > 2:
            kept.append(line)
    return "\n".join(kept)


def _is_junk_token(token: str) -> bool:
    if re.search(r"\d|%", token) or token.lower() in _NEUTRAL_SHORT_TOKENS:
        return False
    if re.fullmatch(r"(.)\1{2,}", token, re.IGNORECASE):
        return True
    if len(token) <= 2:
        return True
    return not token.isupper() and not any(c in _VOWELS for c in token)


def is_graphic_noise(text: str) -> bool:
    """Detect text recovered from charts or illustrations: mostly stray fragments.

    Real prose keeps the share of one- and two-letter fragments and vowel-less lowercase
    tokens well under a third, even with acronyms and figures.
    """
    tokens = [t.strip(".,;:!?()\"'*_~[]{}<>-—–|=&/\\") for t in text.split()]
    tokens = [t for t in tokens if t]
    if len(tokens) < _NOISE_MIN_TOKENS:
        return False
    junk = sum(_is_junk_token(t) for t in tokens)
    return junk / len(tokens) >= _NOISE_JUNK_RATIO


def unwrap_picture_text(text: str) -> str:
    """Keep readable text found inside pictures and drop extractor markers and noise.

    Picture text is flattened to plain lines: cell pipes from detected pseudo-tables and
    hard breaks inside a line are turned into spaces.
    """

    def _replace(match: re.Match[str]) -> str:
        inner = re.sub(r"<br\s*/?>", " ", match.group(1))
        inner = inner.replace("|", " ")
        return f"\n{inner.strip()}\n" if is_readable_text(inner) else "\n"

    return _PICTURE_TEXT_RE.sub(_replace, text)


def _normalize_for_header_detection(line: str) -> str:
    return re.sub(r"[\d\W_]+", "", line).lower()


def _is_page_number_line(line: str) -> bool:
    core = re.sub(r"[*_\s\-–—|.]+", " ", line).strip()
    return bool(core) and _PAGE_NUMBER_RE.fullmatch(core) is not None


def remove_repeated_lines(pages: list[PageText]) -> list[PageText]:
    """Strip recurring headers/footers (>=30% of pages, min 5) and standalone page numbers."""
    if not pages:
        return []

    line_counts: Counter[str] = Counter()
    total_pages = len(pages)

    for page in pages:
        page_seen: set[str] = set()
        for line in page.markdown.split("\n"):
            norm_line = _normalize_for_header_detection(line)
            if len(norm_line) > 5 and norm_line not in page_seen:
                line_counts[norm_line] += 1
                page_seen.add(norm_line)

    threshold = max(5, int(total_pages * 0.3))
    headers_to_remove = {k for k, v in line_counts.items() if v >= threshold}

    cleaned_pages: list[PageText] = []
    for page in pages:
        cleaned_lines: list[str] = []
        for line in page.markdown.split("\n"):
            if _is_page_number_line(line):
                continue

            norm_line = _normalize_for_header_detection(line)
            if len(norm_line) > 5 and norm_line in headers_to_remove:
                continue

            cleaned_lines.append(line)

        page.markdown = "\n".join(cleaned_lines)
        cleaned_pages.append(page)

    return cleaned_pages


def clean_pages(pages: list[PageText]) -> list[PageText]:
    for page in pages:
        page.markdown = strip_inline_html(unwrap_picture_text(normalize_unicode(page.markdown)))
    keep = inline_hyphenated_words([page.markdown for page in pages])
    for page in pages:
        page.markdown = dehyphenate(page.markdown, keep)
        page.markdown = repair_ligatures(page.markdown)
        page.markdown = collapse_whitespace(page.markdown)

    return remove_repeated_lines(pages)
