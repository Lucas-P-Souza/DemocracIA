from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

from democracia.generation.llm_client import LLMClient
from democracia.generation.pipeline import (
    GenerationOutcome,
    abstain_code_for,
    apply_guardrails,
    generate_structured_answer,
)
from democracia.generation.prompts import build_comparator_messages
from democracia.generation.verify import enforce_statement_form, filter_past_actions
from democracia.retrieval.gate import passes_gate
from democracia.schemas import (
    AbstainCode,
    DiscardReason,
    ExtractedProposals,
    RetrievedChunk,
    Statement,
)
from democracia.settings import settings
from democracia.textutils import normalize

KEYWORD_GROUP_SIZE = 4
MAX_ATTEMPTS = 2
# Keyword hits are capped so a long chunk repeating generic words ("estado", "renda") does
# not outrank a terse bulleted list naming the theme once or twice.
MAX_KEYWORD_BOOST = 2

CellStatus = Literal["covered"] | AbstainCode


@dataclass
class Attempt:
    chunk_ids: list[str]
    outcome: GenerationOutcome
    discard_reasons: dict[DiscardReason, int] = field(default_factory=dict)
    off_theme: int = 0


@dataclass
class CellExtraction:
    status: CellStatus
    statements: list[Statement] = field(default_factory=list)
    sources: list[RetrievedChunk] = field(default_factory=list)
    discard_reasons: dict[DiscardReason, int] = field(default_factory=dict)
    attempts: list[Attempt] = field(default_factory=list)
    off_theme_dropped: int = 0

    @property
    def covered(self) -> bool:
        return bool(self.statements)


def theme_question(theme: dict[str, Any], candidate_name: str) -> str:
    return f"Quais são as propostas de {candidate_name} para {theme.get('name', theme['id'])}?"


def retrieval_queries(theme: dict[str, Any]) -> list[str]:
    """Theme name, description and keyword groups, each retrieved separately."""
    keywords = [str(k) for k in theme.get("keywords", [])]
    groups = [
        " ".join(keywords[i : i + KEYWORD_GROUP_SIZE])
        for i in range(0, len(keywords), KEYWORD_GROUP_SIZE)
    ]
    queries = [str(theme.get("name", theme["id"])), str(theme.get("description", "")), *groups]
    return list(dict.fromkeys(q.strip() for q in queries if q.strip()))


def topic_anchor(theme: dict[str, Any]) -> str:
    name = str(theme.get("name", theme["id"]))
    keywords = [str(k) for k in theme.get("keywords", [])]
    return f"{name}: {', '.join(keywords)}" if keywords else name


def topic_anchors(theme: dict[str, Any]) -> list[str]:
    """Texts a comparator statement must be close to: name with keywords, or the description."""
    description = str(theme.get("description", "")).strip()
    return [topic_anchor(theme), description] if description else [topic_anchor(theme)]


def keyword_hits(text: str, keywords: list[str]) -> int:
    normalized = normalize(text)
    return sum(
        bool(re.search(rf"\b{re.escape(normalize(keyword))}\b", normalized))
        for keyword in keywords
        if normalize(keyword)
    )


def _mentions_theme(text: str, keywords: list[str]) -> bool:
    normalized = normalize(text)
    # A short suffix tolerates plurals and gender ("escola", "escolas"; "indígena", "indígenas").
    return any(
        re.search(rf"\b{re.escape(normalize(keyword))}\w{{0,3}}\b", normalized)
        for keyword in keywords
        if normalize(keyword)
    )


def theme_terms(theme: dict[str, Any]) -> list[str]:
    """Keywords plus the name and the longer words of the name and description."""
    name = str(theme.get("name", ""))
    words = re.findall(r"[^\W\d_]{5,}", f"{name} {theme.get('description', '')}")
    terms = [*(str(k) for k in theme.get("keywords", [])), name, *words]
    return list(dict.fromkeys(t for t in terms if t.strip()))


def drop_off_theme(
    statements: list[Statement], context: list[RetrievedChunk], keywords: list[str]
) -> tuple[list[Statement], int]:
    """Drop statements whose cited excerpts never touch the theme.

    Anchoring statements to the theme embedding lets one through when it stretches an
    excerpt about something else. A statement stays when a cited excerpt, or the section
    heading of the cited chunk, names a theme term (see `theme_terms`); no terms keeps all.
    """
    if not keywords:
        return statements, 0
    section_by_chunk = {item.chunk.chunk_id: item.chunk.section_path for item in context}
    kept = [
        statement
        for statement in statements
        if any(
            _mentions_theme(citation.literal_excerpt, keywords)
            or _mentions_theme(section_by_chunk.get(citation.chunk_id, ""), keywords)
            for citation in statement.citations
        )
    ]
    return kept, len(statements) - len(kept)


def retry_context(
    pool: list[RetrievedChunk], shown_ids: set[str], keywords: list[str], size: int
) -> list[RetrievedChunk]:
    """Next chunks not yet shown to the model, those naming theme keywords first."""
    remaining = [item for item in pool if item.chunk.chunk_id not in shown_ids]
    ranked = sorted(
        remaining,
        key=lambda item: (
            -min(keyword_hits(item.chunk.text, keywords), MAX_KEYWORD_BOOST),
            -(item.rerank_score if item.rerank_score is not None else float("-inf")),
        ),
    )
    return ranked[:size]


def _name_variants(candidate: dict[str, Any]) -> list[str]:
    return [candidate.get("name") or "", *candidate.get("aliases", [])]


def extract_cell(
    theme: dict[str, Any],
    candidate: dict[str, Any],
    pool: list[RetrievedChunk],
    llm: LLMClient,
    embedder: Any,
    candidates_metadata: list[dict[str, Any]],
    max_statements: int,
) -> CellExtraction:
    """Extract one candidate's verified proposals on a theme from a reranked chunk pool.

    The first attempt reads the top of the pool; when it yields no verified statement, a
    second attempt reads the next chunks, keyword-matching ones first. Statements pass the
    chat guardrails (topic drift anchored on the theme name and keywords) plus the neutral
    statement form.
    """
    slug = candidate["slug"]
    ballot_name = candidate.get("ballot_name") or candidate.get("name") or slug
    gate = settings.comparator_gate_threshold
    if not pool or (gate is not None and not passes_gate(pool[0].rerank_score, gate)):
        return CellExtraction(status="below_relevance_gate")

    keywords = [str(k) for k in theme.get("keywords", [])]
    question = theme_question(theme, ballot_name)
    discards: Counter[DiscardReason] = Counter()
    outcomes: Counter[str] = Counter()
    attempts: list[Attempt] = []
    off_theme_total = 0
    shown_ids: set[str] = set()
    context = pool[: settings.comparator_context_k]

    for attempt_number in range(MAX_ATTEMPTS):
        if attempt_number > 0:
            context = retry_context(pool, shown_ids, keywords, settings.comparator_retry_context_k)
            if not context:
                break
        context_ids = [item.chunk.chunk_id for item in context]
        shown_ids.update(context_ids)
        messages = build_comparator_messages(
            question=question,
            theme_name=str(theme.get("name", theme["id"])),
            theme_scope=str(theme.get("description", "")),
            retrieved_chunks=context,
            candidate_name=ballot_name,
            candidate_party=candidate.get("party_acronym"),
        )
        outcome, parsed = generate_structured_answer(llm, messages, slug, schema=ExtractedProposals)
        outcomes[outcome] += 1
        kept: list[Statement] = []
        attempt_discards: Counter[DiscardReason] = Counter()
        attempt_off_theme = 0
        if outcome == "statements" and parsed is not None:
            kept, attempt_discards = apply_guardrails(
                parsed,
                context,
                slug,
                topic_anchors(theme),
                embedder,
                candidates_metadata,
                topic_drift_threshold=settings.comparator_topic_drift_threshold,
                # The margin for statements close to their excerpt lets list items from
                # unrelated sections through when the excerpt itself is off-theme.
                excerpt_support=False,
            )
            kept, malformed = enforce_statement_form(kept, ballot_name, _name_variants(candidate))
            attempt_discards["statement_form"] += malformed
            kept, past = filter_past_actions(kept)
            attempt_discards["past_action"] += past
            kept, attempt_off_theme = drop_off_theme(kept, context, theme_terms(theme))
        discards.update(attempt_discards)
        off_theme_total += attempt_off_theme
        attempts.append(
            Attempt(context_ids, outcome, dict(+attempt_discards), off_theme=attempt_off_theme)
        )

        if kept:
            statements = kept[:max_statements]
            cited = {c.chunk_id for s in statements for c in s.citations}
            return CellExtraction(
                status="covered",
                statements=statements,
                sources=[item for item in context if item.chunk.chunk_id in cited],
                discard_reasons=dict(+discards),
                attempts=attempts,
                off_theme_dropped=off_theme_total,
            )

    return CellExtraction(
        status=abstain_code_for(outcomes),
        discard_reasons=dict(+discards),
        attempts=attempts,
        off_theme_dropped=off_theme_total,
    )
