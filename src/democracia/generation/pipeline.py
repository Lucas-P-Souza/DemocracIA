from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from pydantic import ValidationError

from democracia.candidates import load_candidates
from democracia.generation.llm_client import LLMClient, get_llm_client
from democracia.generation.prompts import build_generation_messages
from democracia.generation.verify import (
    filter_topic_drift,
    filter_unsupported_numbers,
    verify_answer,
)
from democracia.retrieval.gate import passes_gate
from democracia.retrieval.search import search
from democracia.schemas import (
    AbstainCode,
    Answer,
    DiscardReason,
    GeneratedAnswer,
    RetrievedChunk,
    Statement,
)
from democracia.settings import settings

logger = logging.getLogger(__name__)


def _normalize_token(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return stripped.lower().strip()


def _statement_dedup_key(text: str) -> str:
    norm = _normalize_token(text)
    norm = re.sub(
        r"^[a-z0-9\s\-]+?\s*(?:propoe|defende|rejeita|apoia|opoe-se a|planeja|pretende)\s*:?\s*",
        "",
        norm,
    )
    norm = re.sub(r"[^\w\s]", "", norm)
    cleaned = " ".join(norm.split())
    return cleaned if len(cleaned) >= 5 else _normalize_token(text)


def _clean_statement_text(text: str) -> str:
    cleaned = text.strip()
    verb_pattern = (
        r"\b(prop[oõ]e|defende|rejeita|apoia|op[oõ]e-se a)\s*/\s*"
        r"(?:prop[oõ]e|defende|rejeita|apoia|reeja|\S+)*"
    )
    cleaned = re.sub(verb_pattern, r"\1", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _is_cross_candidate_attribution(
    text: str, current_slug: str, all_meta: list[dict[str, Any]]
) -> bool:
    norm_text = _normalize_token(text)
    for other in all_meta:
        other_slug = other.get("slug")
        if not other_slug or other_slug == current_slug:
            continue
        names = [other.get("name", ""), other.get("ballot_name", "")] + list(
            other.get("aliases", [])
        )
        for name in names:
            if not name:
                continue
            norm_name = _normalize_token(name)
            if len(norm_name) < 3:
                continue
            pattern = rf"^{re.escape(norm_name)}(?:\s|$)"
            if re.search(pattern, norm_text):
                return True
    return False


@lru_cache(maxsize=1)
def _load_candidates_metadata() -> list[dict[str, Any]]:
    return [c.model_dump() for c in load_candidates()]


def _budget_spent(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _resolve_candidates(candidates: Sequence[str] | None) -> list[str]:
    # Ballot-name order keeps any single candidate from always leading multi-candidate answers.
    metadata = _load_candidates_metadata()
    display_names: dict[str, str] = {
        c["slug"]: str(c.get("ballot_name") or c.get("name") or c["slug"])
        for c in metadata
        if "slug" in c
    }
    slugs: list[str] = list(dict.fromkeys(candidates)) if candidates else list(display_names)
    return sorted(slugs, key=lambda slug: (_normalize_token(display_names.get(slug) or slug), slug))


def _detect_mentioned_candidates(
    question: str,
    available_candidates: Sequence[str],
) -> list[str]:
    metadata = _load_candidates_metadata()
    if not metadata:
        return []

    norm_question = f" {_normalize_token(question)} "
    available_set = set(available_candidates)
    matched: list[str] = []

    for item in metadata:
        slug = item.get("slug", "")
        if slug not in available_set:
            continue

        keywords: set[str] = set()
        if slug:
            keywords.add(slug.replace("-", " "))
        name = item.get("name", "")
        if name:
            keywords.add(name)
        ballot = item.get("ballot_name", "")
        if ballot:
            keywords.add(ballot)
        for alias in item.get("aliases", []):
            if alias:
                keywords.add(alias)

        for kw in keywords:
            norm_kw = _normalize_token(kw)
            if len(norm_kw) < 3:
                continue
            pattern = rf"(?:\b|\s){re.escape(norm_kw)}(?:\b|\s)"
            if re.search(pattern, norm_question):
                matched.append(slug)
                break

    matched_set = set(matched)
    return [slug for slug in available_candidates if slug in matched_set]


def _abstain_code(model_outcomes: Counter[str]) -> AbstainCode:
    if model_outcomes["statements"]:
        return "no_verified_statements"
    if model_outcomes["invalid"]:
        return "invalid_model_output"
    return "model_found_no_basis"


def answer(
    question: str,
    candidates: Sequence[str] | None = None,
    history: list[dict[str, str]] | None = None,
    client: LLMClient | None = None,
    top_k_per_candidate: int | None = None,
    embedder: Any = None,
    reranker: Any = None,
    deadline: float | None = None,
) -> Answer:
    """Answer a question per candidate with verified citations.

    `deadline` is a `time.monotonic()` value; once it passes, no further LLM calls are
    started and the remaining candidates are reported in `skipped_candidates`.
    """
    k = top_k_per_candidate or settings.rerank_top_k_per_candidate
    llm = client or get_llm_client(component="chatbot")
    target_candidates = _resolve_candidates(candidates)

    if len(target_candidates) > 1:
        mentioned = _detect_mentioned_candidates(question, target_candidates)
        if mentioned:
            target_candidates = mentioned

    search_results = search(
        query=question,
        candidates=target_candidates,
        top_k_per_candidate=k,
        embedder=embedder,
        reranker=reranker,
    )

    scored_eligible: list[tuple[str, float, list[RetrievedChunk]]] = []
    for cand, items in search_results.items():
        if not items:
            continue
        passing_chunks = [
            item
            for item in items
            if item.rerank_score is None or passes_gate(item.rerank_score, settings.gate_threshold)
        ]
        if not passing_chunks:
            continue
        best_score = max(
            (item.rerank_score for item in passing_chunks if item.rerank_score is not None),
            default=1.0,
        )
        scored_eligible.append((cand, best_score, passing_chunks))

    if not scored_eligible:
        return Answer(
            question=question,
            abstain=True,
            abstain_reason="O plano de governo não aborda o tema com relevância suficiente.",
            abstain_code="below_relevance_gate",
            verified_statements=[],
            discarded_statements_count=0,
            sources=[],
        )

    cand_metadata_list = _load_candidates_metadata()
    cand_meta = {c.get("slug"): c for c in cand_metadata_list if "slug" in c}
    all_verified: list[Statement] = []
    discard_reasons: Counter[DiscardReason] = Counter()
    model_outcomes: Counter[str] = Counter()
    all_sources: list[RetrievedChunk] = []
    skipped: list[str] = []

    for position, (cand, _score, chunks) in enumerate(scored_eligible):
        if _budget_spent(deadline):
            skipped = [slug for slug, _, _ in scored_eligible[position:]]
            logger.warning("Time budget spent; skipping candidates: %s", ", ".join(skipped))
            break
        cand_info = cand_meta.get(cand, {})
        ballot_name = cand_info.get("ballot_name") or cand_info.get("name") or cand
        party = cand_info.get("party_acronym") or cand_info.get("party") or ""

        messages = build_generation_messages(
            question=question,
            retrieved_chunks=chunks,
            candidate_name=ballot_name,
            candidate_party=party,
            history=history,
        )

        parsed: GeneratedAnswer | None = None
        timed_out = False
        for attempt in range(2):
            if attempt > 0 and _budget_spent(deadline):
                timed_out = True
                break
            raw = llm.generate(messages, schema=GeneratedAnswer)
            try:
                parsed = GeneratedAnswer.model_validate_json(raw)
                break
            except (ValidationError, json.JSONDecodeError) as e:
                logger.warning(
                    "Failed to parse GeneratedAnswer JSON on attempt %d for candidate '%s': %s",
                    attempt + 1,
                    cand,
                    e,
                )

        if timed_out:
            skipped.append(cand)
            continue
        if parsed is None:
            model_outcomes["invalid"] += 1
            continue
        if parsed.no_base or not parsed.statements:
            model_outcomes["no_base"] += 1
            continue
        model_outcomes["statements"] += 1

        verified, unverified_count = verify_answer(parsed, chunks)
        discard_reasons["unverified_citation"] += unverified_count
        verified, unsupported_count = filter_unsupported_numbers(verified, chunks)
        discard_reasons["unsupported_number"] += unsupported_count
        if embedder is not None and verified:
            verified, drift_count = filter_topic_drift(verified, question, embedder)
            discard_reasons["topic_drift"] += drift_count

        unique_verified: list[Statement] = []
        seen_cand_keys: set[str] = set()
        for v in verified:
            if not v.candidate:
                v.candidate = cand
            if cand_metadata_list and _is_cross_candidate_attribution(
                v.text, cand, cand_metadata_list
            ):
                discard_reasons["cross_attribution"] += 1
                continue
            v.text = _clean_statement_text(v.text)
            key = _statement_dedup_key(v.text)
            if key in seen_cand_keys:
                discard_reasons["duplicate"] += 1
                continue
            seen_cand_keys.add(key)
            unique_verified.append(v)

        if unique_verified:
            all_verified.extend(unique_verified)
            cited_chunk_ids = {
                cit.chunk_id for stmt in unique_verified for cit in stmt.citations if cit.chunk_id
            }
            used_chunks = [c for c in chunks if c.chunk.chunk_id in cited_chunk_ids]
            all_sources.extend(used_chunks if used_chunks else chunks)

    if not all_verified:
        if skipped:
            reason = (
                "O tempo limite da consulta foi atingido antes que fosse possível verificar "
                "uma resposta. Selecione menos candidatos e tente novamente."
            )
            code: AbstainCode = "time_budget_exceeded"
        else:
            reason = (
                "As informações encontradas nos planos não foram suficientes "
                "para sustentar afirmações verificáveis com citações literais."
            )
            code = _abstain_code(model_outcomes)
        return Answer(
            question=question,
            abstain=True,
            abstain_reason=reason,
            abstain_code=code,
            verified_statements=[],
            discarded_statements_count=discard_reasons.total(),
            discard_reasons=dict(discard_reasons),
            skipped_candidates=skipped,
            sources=all_sources,
        )

    return Answer(
        question=question,
        abstain=False,
        abstain_reason=None,
        verified_statements=all_verified,
        discarded_statements_count=discard_reasons.total(),
        discard_reasons=dict(discard_reasons),
        skipped_candidates=skipped,
        sources=all_sources,
    )
