import re
import unicodedata
from collections import Counter

from democracia.schemas import PageText


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\xa0\u2002-\u200a\u202f\u205f\u3000]", " ", text)


def dehyphenate(text: str) -> str:
    return re.sub(
        r"([a-zA-ZáéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ])-\s*\n\s*([a-záéíóúâêôãõç])",
        r"\1\2",
        text,
    )


def repair_ligatures(text: str) -> str:
    """Repair words fractured by intra-word bold or italic formatting or font ligatures."""
    pattern = (
        r"([a-zA-ZáéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ])\*{1,2}\s*"
        r"([a-zA-ZáéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ]+?)\s*\*{1,2}"
        r"([a-zA-ZáéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ])"
    )
    return re.sub(pattern, r"\1\2\3", text)


def collapse_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_for_header_detection(line: str) -> str:
    return re.sub(r"[\d\W_]+", "", line).lower()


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
            stripped = line.strip()
            if re.fullmatch(r"[\d\s\.\-\/]+", stripped) and len(stripped) < 10:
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
        page.markdown = normalize_unicode(page.markdown)
        page.markdown = dehyphenate(page.markdown)
        page.markdown = repair_ligatures(page.markdown)
        page.markdown = collapse_whitespace(page.markdown)

    return remove_repeated_lines(pages)
