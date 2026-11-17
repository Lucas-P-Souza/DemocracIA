from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

from democracia.generation.prompts import unpack_markdown_tables
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement
from democracia.settings import settings
from democracia.textutils import normalize_with_offsets

MIN_EXCERPT_LENGTH = 20
EDGE_PUNCTUATION = " .,;:!?\"'-"

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_CHUNK_ID_RE = re.compile(r"\b[0-9a-f]{16}(?:_\d+)?\b")
_DISPLAY_TAG_RE = re.compile(r"<!--.*?-->|<[^<>]{1,80}>", re.DOTALL)
_SCALES = {
    "mil": Decimal(1_000),
    "milhao": Decimal(1_000_000),
    "milhoes": Decimal(1_000_000),
    "bilhao": Decimal(1_000_000_000),
    "bilhoes": Decimal(1_000_000_000),
    "trilhao": Decimal(1_000_000_000_000),
    "trilhoes": Decimal(1_000_000_000_000),
}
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


def _is_word_char(char: str) -> bool:
    return char.isalnum()


class _LiteralIndex:
    def __init__(self, chunk: Chunk) -> None:
        sources = [chunk.text]
        if "|" in chunk.text:
            sources.extend(
                line for line in unpack_markdown_tables(chunk.text).split("\n") if line.strip()
            )
        self.views: list[tuple[str, str, list[int]]] = []
        seen: set[str] = set()
        for source in sources:
            normalized, offsets = normalize_with_offsets(source)
            if normalized and normalized not in seen:
                seen.add(normalized)
                self.views.append((source, normalized, offsets))

    def locate(self, excerpt: str) -> str | None:
        """Return the source span matching the excerpt on word boundaries, or None."""
        needle = normalize_with_offsets(excerpt)[0].strip(EDGE_PUNCTUATION)
        if len(needle) < MIN_EXCERPT_LENGTH:
            return None
        for source, normalized, offsets in self.views:
            pos = normalized.find(needle)
            while pos != -1:
                end = pos + len(needle)
                starts_clean = (
                    pos == 0
                    or not _is_word_char(needle[0])
                    or not _is_word_char(normalized[pos - 1])
                )
                ends_clean = (
                    end == len(normalized)
                    or not _is_word_char(needle[-1])
                    or not _is_word_char(normalized[end])
                )
                if starts_clean and ends_clean:
                    return _display_span(source, offsets[pos], offsets[end - 1] + 1)
                pos = normalized.find(needle, pos + 1)
        return None


def _display_span(source: str, start: int, end: int) -> str:
    while end < len(source) and unicodedata.combining(source[end]):
        end += 1
    span = _DISPLAY_TAG_RE.sub(" ", source[start:end])
    span = re.sub(r"[*_`|]", " ", span)
    return " ".join(span.split())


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


def _numbers(text: str, lenient: bool) -> set[Decimal]:
    """Extract the quantities stated in a text.

    A numeral followed by a scale word ("10 mil", "1,5 bilhão") yields the scaled value. In
    lenient mode, used for source chunks, the bare numeral is also kept so either phrasing
    in the statement is supported.
    """
    normalized = normalize_with_offsets(_CHUNK_ID_RE.sub(" ", text))[0]
    tokens = re.findall(r"\d+(?:[.,]\d+)*|[a-z]+", normalized)
    found: set[Decimal] = set()
    for idx, token in enumerate(tokens):
        if token[0].isdigit():
            value = _parse_number(token)
        elif token in _NUMBER_WORDS:
            value = Decimal(_NUMBER_WORDS[token])
        elif token in _SCALES and (idx == 0 or not _is_quantity(tokens[idx - 1])):
            found.add(_SCALES[token].normalize())
            continue
        else:
            continue
        if value is None:
            continue
        scale = _SCALES.get(tokens[idx + 1]) if idx + 1 < len(tokens) else None
        if scale is None:
            found.add(value)
            continue
        found.add((value * scale).normalize())
        if lenient:
            found.add(value)
    return found


def _is_quantity(token: str) -> bool:
    return token[0].isdigit() or token in _NUMBER_WORDS


def filter_unsupported_numbers(
    statements: list[Statement],
    retrieved: list[RetrievedChunk],
) -> tuple[list[Statement], int]:
    """Drop statements stating quantities that appear in none of the chunks they cite."""
    chunk_numbers = {
        item.chunk.chunk_id: _numbers(item.chunk.text, lenient=True) for item in retrieved
    }
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        available: set[Decimal] = set()
        for citation in statement.citations:
            available |= chunk_numbers.get(citation.chunk_id, set())
        if _numbers(statement.text, lenient=False) <= available:
            kept.append(statement)
        else:
            discarded += 1
    return kept, discarded


def filter_topic_drift(
    statements: list[Statement],
    question: str,
    embedder: Any,
    min_similarity: float | None = None,
) -> tuple[list[Statement], int]:
    """Filter out statements that drift away from the question's semantic topic."""
    threshold = min_similarity if min_similarity is not None else settings.topic_drift_threshold
    if not statements or embedder is None:
        return statements, 0

    q_emb = embedder.encode_query(question)
    texts = [s.text for s in statements]
    s_embs = embedder.encode_documents(texts)

    kept: list[Statement] = []
    discarded = 0
    for s, s_emb in zip(statements, s_embs, strict=False):
        q_sim = float(np.dot(q_emb, s_emb))
        best_sim = q_sim

        if s.citations:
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
