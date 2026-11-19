from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

from democracia.generation.prompts import STATEMENT_VERBS, unpack_markdown_tables
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement
from democracia.settings import settings
from democracia.textutils import (
    BLOCK_TAG_RE,
    FOOTNOTE_TAG_RE,
    INLINE_TAG_RE,
    INTRAWORD_MARKUP_RE,
    INVISIBLE_CHARS_RE,
    block_starts,
    normalize_with_offsets,
)

MIN_EXCERPT_LENGTH = 20
EDGE_PUNCTUATION = " .,;:!?\"'-\u2022"

_CHUNK_ID_RE = re.compile(r"\b[0-9a-f]{16}(?:_\d+)?\b")
_IDENTIFIER_RE = re.compile(r"(?<![a-z0-9])(?:[a-z]+-?\d+[a-z0-9]*|\d+x\d+)(?![a-z0-9])")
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
_UNITS = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5}
_NUMBER_WORDS = {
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
    "duzentos": 200,
    "trezentos": 300,
    "quinhentos": 500,
}


def _extends_word(text: str, idx: int, step: int) -> bool:
    """True if the character at idx continues the token that ends at idx - step.

    Hyphenated prefixes ("não-") continue a word, and a group or decimal separator between
    digits continues a number ("1.500.000", "3,5"), so neither can be cut.
    """
    if not 0 <= idx < len(text):
        return False
    char = text[idx]
    if char.isalnum():
        return True
    beyond, inner = idx + step, idx - step
    if not 0 <= beyond < len(text) or not text[beyond].isalnum():
        return False
    if char == "-":
        return True
    return (
        char in ".," and text[beyond].isdigit() and 0 <= inner < len(text) and text[inner].isdigit()
    )


@dataclass(frozen=True)
class _View:
    source: str
    normalized: str
    offsets: list[int]
    barriers: list[int]

    def crosses_barrier(self, start: int, end: int) -> bool:
        idx = bisect_right(self.barriers, start)
        return idx < len(self.barriers) and self.barriers[idx] < end


class _LiteralIndex:
    def __init__(self, chunk: Chunk) -> None:
        sources = [chunk.text]
        if "|" in chunk.text:
            sources.extend(
                line for line in unpack_markdown_tables(chunk.text).split("\n") if line.strip()
            )
        self.views: list[_View] = []
        seen: set[str] = set()
        for source in sources:
            normalized, offsets = normalize_with_offsets(source)
            if normalized and normalized not in seen:
                seen.add(normalized)
                barriers = sorted({bisect_left(offsets, start) for start in block_starts(source)})
                self.views.append(_View(source, normalized, offsets, barriers))

    def locate(self, excerpt: str) -> str | None:
        """Return the source span matching the excerpt on word boundaries, or None."""
        needle = normalize_with_offsets(excerpt)[0].strip(EDGE_PUNCTUATION)
        if len(needle) < MIN_EXCERPT_LENGTH or "|" in needle:
            return None
        for view in self.views:
            normalized = view.normalized
            pos = normalized.find(needle)
            while pos != -1:
                end = pos + len(needle)
                starts_clean = not needle[0].isalnum() or not _extends_word(normalized, pos - 1, -1)
                ends_clean = not needle[-1].isalnum() or not _extends_word(normalized, end, 1)
                if starts_clean and ends_clean and not view.crosses_barrier(pos, end):
                    return _display_span(view.source, view.offsets[pos], view.offsets[end - 1] + 1)
                pos = normalized.find(needle, pos + 1)
        return None


def _display_span(source: str, start: int, end: int) -> str:
    while end < len(source) and unicodedata.combining(source[end]):
        end += 1
    span = FOOTNOTE_TAG_RE.sub("", source[start:end])
    span = INLINE_TAG_RE.sub("", span)
    span = INVISIBLE_CHARS_RE.sub("", span)
    span = INTRAWORD_MARKUP_RE.sub("", span)
    span = BLOCK_TAG_RE.sub(" ", span)
    span = re.sub(r"[*_`|]", " ", span)
    span = " ".join(span.split())
    # Same spacing rule as matching, so a stored excerpt reads like prose and verifies again.
    return re.sub(r"\( | (?=[,.;:!?)%])", lambda m: m.group().strip(), span)


def verify_answer(
    generated: GeneratedAnswer,
    retrieved: list[RetrievedChunk],
) -> tuple[list[Statement], int]:
    """Keep statements backed by at least one excerpt found literally in a retrieved chunk.

    Matching is exact after normalization (case, accents, punctuation spacing, markup) and
    must start and end on word boundaries, so altered wording, flipped verbs, truncated
    prefixes ("des-", "in-") and changed figures are rejected. Accepted excerpts are replaced
    by the matching span of the source text.
    """
    chunks_by_id = {item.chunk.chunk_id: item.chunk for item in retrieved}
    indexes = {cid: _LiteralIndex(chunk) for cid, chunk in chunks_by_id.items()}

    verified_statements: list[Statement] = []
    discarded_statements_count = 0

    for statement in generated.statements:
        valid_citations: list[Citation] = []
        for citation in statement.citations:
            index = indexes.get(citation.chunk_id)
            if index is None:
                continue
            span = index.locate(citation.literal_excerpt)
            if span is not None:
                valid_citations.append(Citation(chunk_id=citation.chunk_id, literal_excerpt=span))

        if valid_citations:
            first_chunk = chunks_by_id[valid_citations[0].chunk_id]
            verified_statements.append(
                Statement(
                    candidate=first_chunk.candidate,
                    text=statement.text,
                    citations=valid_citations,
                )
            )
        else:
            discarded_statements_count += 1

    return verified_statements, discarded_statements_count


def _parse_number(token: str) -> Decimal | None:
    """Parse a PT-BR numeral: '.' groups thousands, ',' marks decimals ("1.500,5")."""
    if "," in token:
        integer, _, fraction = token.rpartition(",")
        candidate = f"{integer.replace('.', '')}.{fraction}"
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        candidate = token.replace(".", "")
    else:
        candidate = token
    try:
        return Decimal(candidate).normalize()
    except InvalidOperation:
        return None


def _numbers(text: str) -> set[Decimal]:
    """Extract the quantities stated in a text.

    A numeral followed by a scale word ("10 mil", "1,5 bi") yields the scaled value only, so a
    statement cannot drop the scale. Digits glued to letters ("COVID-19", "G20") are
    identifiers, not quantities, and spelled-out compounds ("vinte e cinco") are combined.
    """
    normalized = normalize_with_offsets(_CHUNK_ID_RE.sub(" ", text))[0]
    tokens = re.findall(r"(?<![a-z0-9])(?<![a-z]-)(?<!\d[.,])\d+(?:[.,]\d+)*|[a-z]+", normalized)
    found: set[Decimal] = set()
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token[0].isdigit():
            value = _parse_number(token)
        elif token in _NUMBER_WORDS:
            value = Decimal(_NUMBER_WORDS[token])
            has_unit = idx + 2 < len(tokens) and tokens[idx + 1] == "e"
            if has_unit and tokens[idx + 2] in _UNITS | _NUMBER_WORDS:
                unit = _UNITS.get(tokens[idx + 2]) or _NUMBER_WORDS[tokens[idx + 2]]
                if unit < value:
                    value += unit
                    idx += 2
        else:
            idx += 1
            continue
        if value is not None:
            scale = _SCALES.get(tokens[idx + 1]) if idx + 1 < len(tokens) else None
            found.add((value * scale).normalize() if scale is not None else value)
        idx += 1
    return found


def _identifiers(text: str) -> set[str]:
    normalized = normalize_with_offsets(_CHUNK_ID_RE.sub(" ", text))[0]
    return set(_IDENTIFIER_RE.findall(normalized))


def _identifier_prefix(identifier: str) -> str:
    return re.match(r"[a-z]*", identifier).group()  # type: ignore[union-attr]


def _identifier_supported(identifier: str, chunk_ids: set[str], chunk_words: set[str]) -> bool:
    """An identifier ("BR-163", "6x1") must appear as is; a source naming only the bare word
    ("Covid") supports a qualified form ("COVID-19") unless it uses another qualifier."""
    if identifier in chunk_ids:
        return True
    prefix = _identifier_prefix(identifier)
    return (
        bool(prefix)
        and prefix in chunk_words
        and all(_identifier_prefix(other) != prefix for other in chunk_ids)
    )


def filter_unsupported_numbers(
    statements: list[Statement],
    retrieved: list[RetrievedChunk],
) -> tuple[list[Statement], int]:
    """Drop statements stating quantities or numbered identifiers absent from the cited chunks."""
    evidence = {
        item.chunk.chunk_id: (
            _numbers(item.chunk.text),
            _identifiers(item.chunk.text),
            set(re.findall(r"[a-z]+", normalize_with_offsets(item.chunk.text)[0])),
        )
        for item in retrieved
    }
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        numbers: set[Decimal] = set()
        identifiers: set[str] = set()
        words: set[str] = set()
        for citation in statement.citations:
            chunk_numbers, chunk_ids, chunk_words = evidence.get(
                citation.chunk_id, (set(), set(), set())
            )
            numbers |= chunk_numbers
            identifiers |= chunk_ids
            words |= chunk_words
        supported = _numbers(statement.text) <= numbers and all(
            _identifier_supported(identifier, identifiers, words)
            for identifier in _identifiers(statement.text)
        )
        if supported:
            kept.append(statement)
        else:
            discarded += 1
    return kept, discarded


def filter_topic_drift(
    statements: list[Statement],
    question: str | Sequence[str],
    embedder: Any,
    min_similarity: float | None = None,
    excerpt_support: bool = True,
) -> tuple[list[Statement], int]:
    """Filter out statements that drift away from the question's semantic topic.

    With several anchor texts, a statement is compared against the closest one. With
    `excerpt_support`, a statement faithful to its excerpt gets a small similarity margin.
    """
    threshold = min_similarity if min_similarity is not None else settings.topic_drift_threshold
    if not statements or embedder is None:
        return statements, 0

    anchors = [question] if isinstance(question, str) else list(question)
    anchor_embs = [embedder.encode_query(anchor) for anchor in anchors]
    texts = [s.text for s in statements]
    s_embs = embedder.encode_documents(texts)

    kept: list[Statement] = []
    discarded = 0
    for s, s_emb in zip(statements, s_embs, strict=False):
        q_sim = max(float(np.dot(anchor_emb, s_emb)) for anchor_emb in anchor_embs)
        best_sim = q_sim

        if excerpt_support and s.citations:
            excerpts = [c.literal_excerpt for c in s.citations if c.literal_excerpt]
            if excerpts:
                e_embs = embedder.encode_documents(excerpts)
                e_sims = [float(np.dot(s_emb, e_emb)) for e_emb in e_embs]
                max_e_sim = max(e_sims)
                if max_e_sim >= 0.70 and q_sim >= (threshold - 0.08):
                    best_sim = threshold

        if best_sim >= threshold:
            kept.append(s)
        else:
            discarded += 1

    return kept, discarded


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().rstrip(",:;")


def normalize_statement_form(
    text: str, ballot_name: str, name_variants: Iterable[str]
) -> str | None:
    """Rewrite a statement to open with `ballot_name` and a verb from `STATEMENT_VERBS`.

    The opening may use any of the candidate's name variants and an unaccented or
    capitalized verb ("Marçal propoe"); both are replaced by their canonical forms. Returns
    None when the statement does not open with a known name followed by a listed verb, or
    has nothing after the verb.
    """
    words = text.split()
    folded = [_fold(w) for w in words]
    variants = sorted(
        {v for v in (ballot_name, *name_variants) if v and v.strip()},
        key=lambda v: len(v.split()),
        reverse=True,
    )
    for variant in variants:
        name_words = [_fold(w) for w in variant.split()]
        n = len(name_words)
        if folded[:n] != name_words:
            continue
        for verb in STATEMENT_VERBS:
            verb_words = verb.split()
            end = n + len(verb_words)
            if folded[n:end] != [_fold(w) for w in verb_words] or len(words) <= end:
                continue
            opening = verb_words[:-1] + [words[end - 1]] if len(verb_words) > 1 else verb_words
            return " ".join([ballot_name, *opening, *words[end:]])
    return None


def enforce_statement_form(
    statements: list[Statement], ballot_name: str, name_variants: Iterable[str]
) -> tuple[list[Statement], int]:
    """Keep statements in the neutral "<candidate> <proposal verb> ..." form, normalized."""
    variants = list(name_variants)
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        normalized = normalize_statement_form(statement.text, ballot_name, variants)
        if normalized is None:
            discarded += 1
            continue
        statement.text = normalized
        kept.append(statement)
    return kept, discarded


# First-person plural verbs that open a record of government actions ("Recriamos e expandimos
# o Bolsa Família"). Plans state commitments with the future or "vamos", and positions with
# verbs such as "defendemos" or "apoiamos", which are deliberately absent.
PAST_ACTION_OPENERS = frozenset(
    {
        "adotamos",
        "aprovamos",
        "construimos",
        "conquistamos",
        "criamos",
        "entregamos",
        "expandimos",
        "fizemos",
        "implantamos",
        "implementamos",
        "investimos",
        "lancamos",
        "recriamos",
        "reduzimos",
        "retomamos",
        "tivemos",
    }
)


def _opens_with_past_action(excerpt: str) -> bool:
    words = re.findall(r"[a-z]+", normalize_with_offsets(excerpt)[0])
    return bool(words) and words[0] in PAST_ACTION_OPENERS


def filter_past_actions(statements: list[Statement]) -> tuple[list[Statement], int]:
    """Drop statements whose every citation opens with an account of past government action."""
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        excerpts = [c.literal_excerpt for c in statement.citations]
        if excerpts and all(_opens_with_past_action(e) for e in excerpts):
            discarded += 1
        else:
            kept.append(statement)
    return kept, discarded
