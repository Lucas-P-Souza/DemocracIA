from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from democracia.generation.past_actions import is_past_action_account
from democracia.generation.prompts import STATEMENT_VERBS, unpack_markdown_tables
from democracia.generation.quantities import (
    counts_match_excerpts,
    extract_figures,
    figures_supported,
)
from democracia.generation.support import excerpt_drops_negation, statement_supported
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
MAX_PRECEDING_CHARS = 200
EDGE_PUNCTUATION = " .,;:!?\"'-\u2022"
# A space between a group of up to three digits and one of exactly three groups thousands
# ("1 500 000", often written with a non-breaking space).
_LEADING_GROUP_RE = re.compile(r"(?<!\d)\d{1,3}$")
_TRAILING_GROUP_RE = re.compile(r"\d{3}(?!\d)")
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n")


def _extends_word(text: str, idx: int, step: int) -> bool:
    """True if the character at idx continues the token that ends at idx - step.

    Hyphenated prefixes ("não-") continue a word, and a group or decimal separator between
    digits continues a number ("1.500.000", "3,5", "1 500 000"), as does the dash of a
    percentage range ("30%-40%"), so none of them can be cut.
    """
    if not 0 <= idx < len(text):
        return False
    char = text[idx]
    if char.isalnum():
        return True
    beyond, inner = idx + step, idx - step
    if not 0 <= beyond < len(text) or not 0 <= inner < len(text):
        return False
    if char == "-" and text[inner].isdigit() and text[beyond] == "%":
        return True
    if not text[beyond].isalnum():
        return False
    if char == "-":
        return True
    if char == " ":
        return _LEADING_GROUP_RE.search(text[max(0, idx - 4) : idx]) is not None and (
            _TRAILING_GROUP_RE.match(text[idx + 1 : idx + 5]) is not None
        )
    return char in ".," and text[beyond].isdigit() and text[inner].isdigit()


@dataclass(frozen=True)
class _View:
    source: str
    normalized: str
    offsets: list[int]
    barriers: list[int]
    paragraphs: list[int]

    def crosses_barrier(self, start: int, end: int) -> bool:
        idx = bisect_right(self.barriers, start)
        return idx < len(self.barriers) and self.barriers[idx] < end

    def preceding(self, pos: int) -> str:
        """Text before `pos` back to the start of its paragraph, list item or heading body."""
        start = max(0, pos - MAX_PRECEDING_CHARS)
        for limits in (self.barriers, self.paragraphs):
            idx = bisect_right(limits, pos) - 1
            if idx >= 0:
                start = max(start, limits[idx])
        return self.normalized[start:pos]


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
                paragraphs = [
                    bisect_left(offsets, match.end())
                    for match in _PARAGRAPH_BREAK_RE.finditer(source)
                ]
                self.views.append(_View(source, normalized, offsets, barriers, paragraphs))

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
                ends_clean = not (needle[-1].isalnum() or needle[-1] == "%") or not _extends_word(
                    normalized, end, 1
                )
                if (
                    starts_clean
                    and ends_clean
                    and not view.crosses_barrier(pos, end)
                    and not excerpt_drops_negation(view.preceding(pos), needle)
                ):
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
    candidate: str | None = None,
) -> tuple[list[Statement], int]:
    """Keep statements backed by at least one excerpt found literally in a retrieved chunk.

    Matching is exact after normalization (case, accents, punctuation spacing, markup), must
    start and end on word and number boundaries and may not run across a list item or the
    line under a heading, so altered wording, flipped verbs, truncated prefixes ("des-",
    "in-"), cut figures and joined items are rejected. Accepted excerpts are replaced by the
    matching span of the source text.

    Every citation must come from the plan of the statement's candidate: `candidate` when
    given, else the statement's own `candidate`, else the plan of its first valid citation.
    """
    chunks_by_id = {item.chunk.chunk_id: item.chunk for item in retrieved}
    indexes = {cid: _LiteralIndex(chunk) for cid, chunk in chunks_by_id.items()}

    verified_statements: list[Statement] = []
    discarded_statements_count = 0

    for statement in generated.statements:
        located: list[Citation] = []
        for citation in statement.citations:
            index = indexes.get(citation.chunk_id)
            if index is None:
                continue
            span = index.locate(citation.literal_excerpt)
            if span is not None:
                located.append(Citation(chunk_id=citation.chunk_id, literal_excerpt=span))

        owner = candidate or statement.candidate
        if owner is None and located:
            owner = chunks_by_id[located[0].chunk_id].candidate
        valid_citations = [c for c in located if chunks_by_id[c.chunk_id].candidate == owner]

        if valid_citations:
            verified_statements.append(
                Statement(candidate=owner, text=statement.text, citations=valid_citations)
            )
        else:
            discarded_statements_count += 1

    return verified_statements, discarded_statements_count


def filter_unsupported_numbers(statements: list[Statement]) -> tuple[list[Statement], int]:
    """Drop statements stating quantities or numbered identifiers absent from their excerpts.

    Evidence is the cited excerpts, not the whole chunk, so a figure stated elsewhere in the
    chunk (another program, another year) cannot back the statement, and with several
    excerpts a figure must come from one that names what the statement counts with it.
    """
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        excerpts = [c.literal_excerpt for c in statement.citations]
        evidence = extract_figures(" \n ".join(excerpts))
        claimed = extract_figures(statement.text)
        supported = figures_supported(claimed, evidence)
        if supported and len(excerpts) > 1:
            supported = counts_match_excerpts(claimed, [extract_figures(e) for e in excerpts])
        if supported:
            kept.append(statement)
        else:
            discarded += 1
    return kept, discarded


def filter_unsupported_statements(statements: list[Statement]) -> tuple[list[Statement], int]:
    """Drop statements their excerpts do not back: little shared content, a flipped negation
    or an opposite policy verb on the same object."""
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        excerpts = [c.literal_excerpt for c in statement.citations]
        names = (statement.candidate or "").split("-")
        if statement_supported(statement.text, excerpts, names):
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


def filter_past_actions(statements: list[Statement]) -> tuple[list[Statement], int]:
    """Drop statements without citations or whose every citation reports a past action."""
    kept: list[Statement] = []
    discarded = 0
    for statement in statements:
        excerpts = [c.literal_excerpt for c in statement.citations]
        if not excerpts or all(is_past_action_account(e) for e in excerpts):
            discarded += 1
        else:
            kept.append(statement)
    return kept, discarded
