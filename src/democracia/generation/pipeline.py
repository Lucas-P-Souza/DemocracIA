from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

import yaml
from pydantic import ValidationError

from democracia.generation.llm_client import LLMClient, get_llm_client
from democracia.generation.prompts import build_generation_messages
from democracia.generation.verify import verify_answer
from democracia.retrieval.gate import passes_gate
from democracia.retrieval.search import search
from democracia.schemas import Answer, GeneratedAnswer, RetrievedChunk, Statement
from democracia.settings import settings

logger = logging.getLogger(__name__)


def _resolve_candidates(candidates: Sequence[str] | None) -> list[str]:
    if candidates:
        return list(candidates)
    config_path = settings.data_dir.parent / "config" / "candidates.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return [c["slug"] for c in data.get("candidates", [])]
    return []


def answer(
    question: str,
    candidates: Sequence[str] | None = None,
    history: list[dict[str, str]] | None = None,
    client: LLMClient | None = None,
    top_k_per_candidate: int | None = None,
    embedder: Any = None,
    reranker: Any = None,
) -> Answer:
    k = top_k_per_candidate or settings.rerank_top_k_per_candidate
    llm = client or get_llm_client(component="chatbot")
    target_candidates = _resolve_candidates(candidates)

    search_results = search(
        query=question,
        candidates=target_candidates,
        top_k_per_candidate=k,
        embedder=embedder,
        reranker=reranker,
    )

    eligible_by_candidate: dict[str, list[RetrievedChunk]] = {}
    for cand, items in search_results.items():
        if not items:
            continue
        best_score = max(
            (item.rerank_score for item in items if item.rerank_score is not None),
            default=None,
        )
        if best_score is not None and passes_gate(best_score, settings.gate_threshold):
            eligible_by_candidate[cand] = items

    if not eligible_by_candidate:
        return Answer(
            question=question,
            abstain=True,
            abstain_reason="O plano de governo não aborda o tema com relevância suficiente.",
            verified_statements=[],
            discarded_statements_count=0,
            sources=[],
        )

    all_verified: list[Statement] = []
    total_discarded = 0
    all_sources: list[RetrievedChunk] = []

    for cand, chunks in eligible_by_candidate.items():
        all_sources.extend(chunks)
        messages = build_generation_messages(question, chunks, history=history)

        parsed: GeneratedAnswer | None = None
        for attempt in range(2):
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

        if not parsed or parsed.no_base or not parsed.statements:
            continue

        verified, discarded = verify_answer(parsed, chunks)
        all_verified.extend(verified)
        total_discarded += discarded

    if not all_verified:
        return Answer(
            question=question,
            abstain=True,
            abstain_reason=(
                "As informações encontradas nos planos não foram suficientes "
                "para sustentar afirmações verificáveis com citações literais."
            ),
            verified_statements=[],
            discarded_statements_count=total_discarded,
            sources=all_sources,
        )

    return Answer(
        question=question,
        abstain=False,
        abstain_reason=None,
        verified_statements=all_verified,
        discarded_statements_count=total_discarded,
        sources=all_sources,
    )
