import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

import pymupdf
from pydantic import BaseModel, model_validator

from democracia.textutils import normalize

QuestionType = Literal["answerable", "not_addressed", "comparative"]

MIN_EXCERPT_CHARS = 40
MAX_EXCERPT_CHARS = 200
TOC_LEADER_RE = re.compile(r"(?:\.\s?){8,}")
TOC_MIN_LEADERS = 3
SHADOW_TOLERANCE_PT = 3.0


class GoldenItem(BaseModel):
    id: str
    question: str
    candidate: str | None
    type: QuestionType
    theme: str
    expected_pages: tuple[int, int] | None = None
    key_excerpt: str | None = None
    source: Literal["pdf"] = "pdf"
    note: str | None = None
    keywords: list[str] = []
    addressed_by: list[str] = []

    @model_validator(mode="after")
    def _check_type_fields(self) -> Self:
        if self.type == "answerable":
            if not self.candidate or self.expected_pages is None or not self.key_excerpt:
                raise ValueError("answerable items need candidate, expected_pages and key_excerpt")
            start, end = self.expected_pages
            if start < 1 or end < start:
                raise ValueError(f"invalid expected_pages {self.expected_pages}")
        else:
            if self.expected_pages is not None or self.key_excerpt is not None:
                raise ValueError(f"{self.type} items must not set expected_pages or key_excerpt")
            if not self.keywords or not self.addressed_by or not self.note:
                raise ValueError(f"{self.type} items need keywords, addressed_by and note")
        if self.type == "comparative" and self.candidate is not None:
            raise ValueError("comparative items must not set a candidate")
        if self.type == "not_addressed" and not self.candidate:
            raise ValueError("not_addressed items need a candidate")
        return self


def load_golden_set(path: Path, types: Collection[QuestionType] | None = None) -> list[GoldenItem]:
    with open(path, encoding="utf-8") as f:
        items = [GoldenItem.model_validate(json.loads(line)) for line in f if line.strip()]
    if types is None:
        return items
    return [item for item in items if item.type in types]


def contains_term(normalized_text: str, term: str) -> bool:
    """Match a keyword as a word prefix, so stems like "aposentad" match inflected forms."""
    pattern = r"(?<![a-z0-9])" + re.escape(normalize(term))
    return re.search(pattern, normalized_text) is not None


def matched_terms(normalized_text: str, terms: Iterable[str]) -> list[str]:
    return [term for term in terms if contains_term(normalized_text, term)]


def extract_page_texts(pdf_path: Path) -> list[str]:
    """Return the normalized text of each PDF page, dropping shadow copies of lines.

    Some plans render bold text by drawing each line twice at nearly the same position,
    which would otherwise duplicate every phrase in the extracted text.
    """
    texts: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            kept: list[tuple[str, float, float]] = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"])
                    x0, y0 = line["bbox"][0], line["bbox"][1]
                    if any(
                        text == seen
                        and abs(x0 - sx) < SHADOW_TOLERANCE_PT
                        and abs(y0 - sy) < SHADOW_TOLERANCE_PT
                        for seen, sx, sy in kept
                    ):
                        continue
                    kept.append((text, x0, y0))
            texts.append(normalize("\n".join(text for text, _, _ in kept)))
    return texts


def is_toc_page(page_text: str) -> bool:
    return len(TOC_LEADER_RE.findall(page_text)) >= TOC_MIN_LEADERS


def page_range_text(pages: Sequence[str], expected_pages: tuple[int, int]) -> str:
    start, end = expected_pages
    return " ".join(pages[start - 1 : end])


def validate_golden_set(
    items: Sequence[GoldenItem],
    pdf_pages: Mapping[str, Sequence[str]],
    chunk_texts: Mapping[str, Sequence[str]],
    themes: Collection[str],
) -> list[str]:
    """Check every item against the source plans and return human-readable failures.

    ``pdf_pages`` maps a candidate slug to its normalized page texts (index 0 is page 1)
    and ``chunk_texts`` maps it to the normalized texts of its indexed chunks.
    """
    errors: list[str] = []
    seen_ids: set[str] = set()
    candidates = set(pdf_pages)
    corpus = {
        slug: " ".join(pdf_pages[slug]) + " " + " ".join(chunk_texts.get(slug, []))
        for slug in candidates
    }

    for item in items:
        prefix = f"{item.id}:"
        if item.id in seen_ids:
            errors.append(f"{prefix} duplicate id")
        seen_ids.add(item.id)
        if item.theme not in themes:
            errors.append(f"{prefix} unknown theme '{item.theme}'")
        if item.candidate is not None and item.candidate not in candidates:
            errors.append(f"{prefix} unknown candidate '{item.candidate}'")
            continue
        unknown = sorted(set(item.addressed_by) - candidates)
        if unknown:
            errors.append(f"{prefix} unknown candidates in addressed_by: {unknown}")
            continue

        if item.type == "answerable" and item.candidate:
            errors.extend(
                _check_answerable(
                    item, pdf_pages[item.candidate], chunk_texts.get(item.candidate, [])
                )
            )
        elif item.type == "not_addressed" and item.candidate:
            errors.extend(_check_not_addressed(item, item.candidate, corpus))
        else:
            errors.extend(_check_comparative(item, corpus))

    return errors


def _check_answerable(item: GoldenItem, pages: Sequence[str], chunks: Sequence[str]) -> list[str]:
    prefix = f"{item.id}:"
    if item.key_excerpt is None or item.expected_pages is None:
        return [f"{prefix} missing key_excerpt or expected_pages"]
    errors: list[str] = []
    start, end = item.expected_pages
    excerpt = normalize(item.key_excerpt)

    if not MIN_EXCERPT_CHARS <= len(item.key_excerpt) <= MAX_EXCERPT_CHARS:
        errors.append(f"{prefix} key_excerpt has {len(item.key_excerpt)} chars")
    if end > len(pages):
        return [*errors, f"{prefix} expected_pages {item.expected_pages} beyond {len(pages)} pages"]
    if any(is_toc_page(pages[number - 1]) for number in range(start, end + 1)):
        errors.append(f"{prefix} expected_pages include a table-of-contents page")
    if excerpt not in page_range_text(pages, item.expected_pages):
        errors.append(f"{prefix} key_excerpt not found on PDF pages {item.expected_pages}")
    if not any(excerpt in chunk for chunk in chunks):
        errors.append(f"{prefix} key_excerpt not found in any indexed chunk")
    return errors


def _check_not_addressed(item: GoldenItem, candidate: str, corpus: Mapping[str, str]) -> list[str]:
    prefix = f"{item.id}:"
    errors: list[str] = []
    found = matched_terms(corpus[candidate], item.keywords)
    if found:
        errors.append(f"{prefix} keywords present in the candidate's plan: {found}")
    if candidate in item.addressed_by:
        errors.append(f"{prefix} addressed_by lists the candidate itself")
    missing = [slug for slug in item.addressed_by if not matched_terms(corpus[slug], item.keywords)]
    if missing:
        errors.append(f"{prefix} no keyword found in addressed_by plans: {missing}")
    return errors


def _check_comparative(item: GoldenItem, corpus: Mapping[str, str]) -> list[str]:
    prefix = f"{item.id}:"
    expected = sorted(slug for slug, text in corpus.items() if matched_terms(text, item.keywords))
    if len(expected) < 2:
        return [f"{prefix} keywords match fewer than two plans"]
    if sorted(item.addressed_by) != expected:
        return [f"{prefix} addressed_by {sorted(item.addressed_by)} != keyword matches {expected}"]
    return []
