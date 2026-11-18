from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Collection, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from democracia.candidates import load_candidates as load_candidate_models
from democracia.comparator.extraction import (
    KEYWORD_GROUP_SIZE,
    MAX_ATTEMPTS,
    MAX_KEYWORD_BOOST,
    CellExtraction,
    extract_cell,
    retrieval_queries,
    theme_question,
    topic_anchor,
    topic_anchors,
)
from democracia.generation.llm_client import LLMClient, get_llm_client
from democracia.generation.prompts import COMPARATOR_PROMPT_VERSION, STATEMENT_VERBS
from democracia.generation.verify import PAST_ACTION_OPENERS
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.retrieval.search import multi_query_search
from democracia.schemas import RetrievedChunk
from democracia.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

EXCLUDED_THEMES = frozenset({"others"})
MAX_STATEMENTS_PER_CELL = 3
DIAGNOSTIC_POOL_SIZE = 16
UNCOVERED_MESSAGES = {
    "below_relevance_gate": "Nenhuma proposta sobre este eixo foi encontrada no plano.",
    "model_found_no_basis": "Nenhuma proposta sobre este eixo foi encontrada no plano.",
    "invalid_model_output": (
        "Não foi possível extrair propostas verificáveis do plano para este eixo."
    ),
    "no_verified_statements": (
        "Não foi possível extrair propostas verificáveis do plano para este eixo."
    ),
}


def load_themes() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "config" / "themes.yaml"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("themes", [])


def load_candidates() -> list[dict[str, Any]]:
    # Config order without registration status keeps the build keys of existing comparison
    # files stable; neither affects the generated cells.
    return [
        c.model_dump(exclude={"status", "status_note"})
        for c in load_candidate_models(sort_by_ballot_name=False)
    ]


def comparisons_dir() -> Path:
    return PROJECT_ROOT / "data" / "comparisons"


def load_comparison(theme_id: str) -> dict[str, Any] | None:
    comp_file = comparisons_dir() / f"{theme_id}.json"
    if not comp_file.exists():
        return None
    try:
        with open(comp_file, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load comparison file %s: %s", comp_file, exc)
        return None


def load_comparator_themes() -> list[dict[str, Any]]:
    return [t for t in load_themes() if t.get("id") not in EXCLUDED_THEMES]


def index_fingerprint() -> str:
    """Hash of the indexed chunk IDs; comparisons built on another index are stale."""
    chunks_file = settings.index_dir / "chunks.jsonl"
    if not chunks_file.exists():
        raise FileNotFoundError(f"Index not found: {chunks_file}. Run the index command first.")
    ids = sorted(json.loads(line)["chunk_id"] for line in chunks_file.open(encoding="utf-8"))
    return hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()[:12]


def _build_key(theme: dict[str, Any], model: str, candidates: list[dict[str, Any]]) -> str:
    """Hash of every input that changes a cell besides the index itself."""
    inputs = {
        "question_template": theme_question(theme, "{candidate}"),
        "theme_scope": theme.get("description", ""),
        "retrieval_queries": retrieval_queries(theme),
        "topic_anchors": topic_anchors(theme),
        "model": model,
        "prompt_version": COMPARATOR_PROMPT_VERSION,
        "statement_verbs": list(STATEMENT_VERBS),
        "past_action_openers": sorted(PAST_ACTION_OPENERS),
        "gate_threshold": settings.comparator_gate_threshold,
        "topic_drift_threshold": settings.comparator_topic_drift_threshold,
        "context_k": settings.comparator_context_k,
        "retry_context_k": settings.comparator_retry_context_k,
        "max_attempts": MAX_ATTEMPTS,
        "keyword_group_size": KEYWORD_GROUP_SIZE,
        "max_keyword_boost": MAX_KEYWORD_BOOST,
        "retrieve_k_per_candidate": settings.retrieve_k_per_candidate,
        "rrf_k": settings.rrf_k,
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model,
        "max_statements": MAX_STATEMENTS_PER_CELL,
        "candidates": candidates,
    }
    encoded = json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]


def _is_current(path: Path, fingerprint: str, build_key: str) -> bool:
    if not path.exists():
        return False
    data = load_comparison(path.stem)
    return bool(
        data and data.get("index_fingerprint") == fingerprint and data.get("build_key") == build_key
    )


def _write_atomically(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _diagnostics(pool: list[RetrievedChunk], extraction: CellExtraction) -> dict[str, Any]:
    return {
        "pool_size": len(pool),
        "retrieved": [
            {
                "chunk_id": item.chunk.chunk_id,
                "page": item.chunk.start_page,
                "rerank_score": _round_score(item.rerank_score),
            }
            for item in pool[:DIAGNOSTIC_POOL_SIZE]
        ],
        "attempts": [
            {
                "chunk_ids": attempt.chunk_ids,
                "outcome": attempt.outcome,
                "discard_reasons": attempt.discard_reasons,
            }
            for attempt in extraction.attempts
        ],
    }


def _round_score(score: float | None) -> float | None:
    return round(score, 4) if score is not None else None


def _build_cell(
    candidate: dict[str, Any], pool: list[RetrievedChunk], extraction: CellExtraction
) -> dict[str, Any]:
    covered = extraction.covered
    cell: dict[str, Any] = {
        "candidate_name": candidate.get("ballot_name") or candidate.get("name"),
        "party": candidate.get("party_acronym"),
        "covered": covered,
        "status": extraction.status,
        "status_message": None if covered else UNCOVERED_MESSAGES.get(extraction.status),
        "statements": [s.model_dump() for s in extraction.statements],
        "sources": [
            {
                "chunk_id": item.chunk.chunk_id,
                "page": item.chunk.start_page,
                "end_page": item.chunk.end_page,
                "section": item.chunk.section_path,
                "text": item.chunk.text,
            }
            for item in extraction.sources
        ],
        "discard_reasons": extraction.discard_reasons,
        "attempts": len(extraction.attempts),
        "best_rerank_score": _round_score(pool[0].rerank_score) if pool else None,
    }
    if not covered:
        cell["diagnostics"] = _diagnostics(pool, extraction)
    return cell


def build_comparisons(
    theme_id: str | None = None,
    force: bool = False,
    client: LLMClient | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    output_dir: Path | None = None,
    cells: Mapping[str, Collection[str]] | None = None,
) -> dict[str, Path]:
    """Precompute theme x candidate cells of verified proposals.

    Each cell retrieves with the theme name, description and keyword groups, reranks the
    union against the theme name and keywords (terse bulleted plans rank far better against
    keywords than against a question naming the candidate) and asks the comparator model a
    short question, retrying once on the next chunks when nothing verifiable comes back.
    Uncovered cells record why (`status`) and what was tried (`diagnostics`). `cells`
    restricts the build to some candidates per theme; files built on another index or with
    other settings are rebuilt.
    """
    target_dir = output_dir or comparisons_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    themes = load_comparator_themes()
    if theme_id:
        themes = [t for t in themes if t.get("id") == theme_id]
        if not themes:
            raise ValueError(f"Unknown or excluded comparator theme: '{theme_id}'")
    if cells is not None:
        unknown = set(cells) - {t["id"] for t in themes}
        if unknown:
            raise ValueError(f"Unknown or excluded comparator themes: {sorted(unknown)}")
        themes = [t for t in themes if t["id"] in cells]
    all_candidates = load_candidates()
    fingerprint = index_fingerprint()

    llm = client or get_llm_client(component="comparator", model=settings.comparator_model)
    model_name = getattr(llm, "model", settings.llm_model)
    own_embedder = embedder is None
    own_reranker = reranker is None
    shared_embedder = embedder or Embedder(settings.embed_model, device="cpu", fp16=False)
    shared_reranker = reranker or Reranker(settings.rerank_model, device="cuda", fp16=True)

    generated_files: dict[str, Path] = {}
    pending: list[tuple[dict[str, Any], list[dict[str, Any]], str]] = []
    for theme in themes:
        tid = theme["id"]
        candidates = (
            [c for c in all_candidates if c["slug"] in cells[tid]]
            if cells is not None
            else all_candidates
        )
        build_key = _build_key(theme, model_name, candidates)
        if not force and _is_current(target_dir / f"{tid}.json", fingerprint, build_key):
            logger.info("Comparison for '%s' is up to date; skipping.", tid)
            generated_files[tid] = target_dir / f"{tid}.json"
            continue
        pending.append((theme, candidates, build_key))

    try:
        # Every pool is reranked before the first LLM call and the reranker is released, so
        # the comparator model gets the whole GPU instead of being partly offloaded to CPU.
        pools: dict[tuple[str, str], list[RetrievedChunk]] = {}
        for theme, candidates, _ in pending:
            queries = retrieval_queries(theme)
            query_embeddings = [shared_embedder.encode_query(q).tolist() for q in queries]
            for cand in candidates:
                pools[(theme["id"], cand["slug"])] = multi_query_search(
                    queries,
                    query_embeddings,
                    rerank_query=topic_anchor(theme),
                    candidate=cand["slug"],
                    reranker=shared_reranker,
                )
        shared_reranker.unload()

        for theme, candidates, build_key in pending:
            tid = theme["id"]
            theme_cells: dict[str, dict[str, Any]] = {}
            for cand in candidates:
                pool = pools[(tid, cand["slug"])]
                extraction = extract_cell(
                    theme,
                    cand,
                    pool,
                    llm,
                    shared_embedder,
                    all_candidates,
                    MAX_STATEMENTS_PER_CELL,
                )
                theme_cells[cand["slug"]] = _build_cell(cand, pool, extraction)
            payload = {
                "theme": tid,
                "theme_name": theme.get("name", tid),
                "description": theme.get("description", ""),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "model": model_name,
                "prompt_version": COMPARATOR_PROMPT_VERSION,
                "gate_threshold": settings.comparator_gate_threshold,
                "index_fingerprint": fingerprint,
                "build_key": build_key,
                "candidates": theme_cells,
            }
            target_path = target_dir / f"{tid}.json"
            _write_atomically(target_path, payload)
            covered = sum(cell["covered"] for cell in theme_cells.values())
            logger.info(
                "Comparison '%s': %d/%d candidates covered.", tid, covered, len(theme_cells)
            )
            generated_files[tid] = target_path
    finally:
        if own_embedder:
            shared_embedder.unload()
        if own_reranker:
            shared_reranker.unload()

    return generated_files
