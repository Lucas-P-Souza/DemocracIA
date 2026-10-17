from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from democracia.generation.llm_client import LLMClient, get_llm_client
from democracia.generation.prompts import build_generation_messages
from democracia.generation.verify import verify_answer
from democracia.indexing.embed import Embedder
from democracia.retrieval.gate import passes_gate
from democracia.retrieval.rerank import Reranker
from democracia.retrieval.search import search
from democracia.schemas import GeneratedAnswer, RetrievedChunk
from democracia.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

COMPARATOR_PROMPT_VERSION = "1.0.0"


def load_themes() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "config" / "themes.yaml"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("themes", [])


def load_candidates() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "config" / "candidates.yaml"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("candidates", [])


def load_comparison(theme_id: str) -> dict[str, Any] | None:
    comp_file = PROJECT_ROOT / "data" / "comparisons" / f"{theme_id}.json"
    if not comp_file.exists():
        return None
    try:
        with open(comp_file, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load comparison file %s: %s", comp_file, exc)
        return None


def build_comparisons(
    theme_id: str | None = None,
    force: bool = False,
    client: LLMClient | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> dict[str, Path]:
    output_dir = PROJECT_ROOT / "data" / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    themes = load_themes()
    if theme_id:
        themes = [t for t in themes if t.get("id") == theme_id]

    candidates = load_candidates()
    candidate_slugs = [c["slug"] for c in candidates]

    llm = client or get_llm_client(component="comparator")
    own_embedder = False
    if embedder is None:
        embedder = Embedder(settings.embed_model, fp16=True)
        own_embedder = True

    own_reranker = False
    if reranker is None:
        reranker = Reranker(settings.rerank_model, fp16=True)
        own_reranker = True

    generated_files: dict[str, Path] = {}

    for theme in themes:
        tid = theme["id"]
        target_path = output_dir / f"{tid}.json"
        if target_path.exists() and not force:
            logger.info("Comparison file %s already exists. Skipping.", target_path)
            generated_files[tid] = target_path
            continue

        theme_name = theme.get("name", tid)
        theme_desc = theme.get("description", "")
        query = f"Propostas e metas governamentais sobre {theme_name}: {theme_desc}"
        search_results = search(
            query=query,
            candidates=candidate_slugs,
            top_k_per_candidate=6,
            embedder=embedder,
            reranker=reranker,
        )

        candidates_data: dict[str, Any] = {}

        for cand in candidates:
            slug = cand["slug"]
            items: list[RetrievedChunk] = search_results.get(slug, [])
            passing_items = [
                item
                for item in items
                if item.rerank_score is not None
                and passes_gate(item.rerank_score, settings.gate_threshold)
            ]

            if not passing_items:
                candidates_data[slug] = {
                    "candidate_name": cand.get("ballot_name", cand.get("name")),
                    "party": cand.get("party_acronym"),
                    "covered": False,
                    "statements": [],
                    "sources": [],
                }
                continue

            messages = build_generation_messages(
                question=f"Quais as propostas de governo para {theme.get('name', tid)}?",
                retrieved_chunks=passing_items,
            )

            raw = llm.generate(messages, schema=GeneratedAnswer)
            try:
                parsed = GeneratedAnswer.model_validate_json(raw)
            except Exception as exc:
                logger.warning(
                    "Failed to parse comparator answer JSON for candidate %s: %s", slug, exc
                )
                parsed = None

            if not parsed or parsed.no_base or not parsed.statements:
                candidates_data[slug] = {
                    "candidate_name": cand.get("ballot_name", cand.get("name")),
                    "party": cand.get("party_acronym"),
                    "covered": False,
                    "statements": [],
                    "sources": [],
                }
                continue

            verified, _ = verify_answer(parsed, passing_items)
            if not verified:
                candidates_data[slug] = {
                    "candidate_name": cand.get("ballot_name", cand.get("name")),
                    "party": cand.get("party_acronym"),
                    "covered": False,
                    "statements": [],
                    "sources": [],
                }
                continue

            candidates_data[slug] = {
                "candidate_name": cand.get("ballot_name", cand.get("name")),
                "party": cand.get("party_acronym"),
                "covered": True,
                "statements": [s.model_dump() for s in verified],
                "sources": [
                    {
                        "chunk_id": it.chunk.chunk_id,
                        "page": it.chunk.start_page,
                        "section": it.chunk.section_path,
                        "text": it.chunk.text,
                    }
                    for it in passing_items
                ],
            }

        payload = {
            "theme": tid,
            "theme_name": theme.get("name", tid),
            "description": theme.get("description", ""),
            "generated_at": datetime.now().isoformat(),
            "model": settings.llm_model,
            "prompt_version": COMPARATOR_PROMPT_VERSION,
            "candidates": candidates_data,
        }

        target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        generated_files[tid] = target_path

    if own_embedder:
        embedder.unload()
    if own_reranker:
        reranker.unload()

    return generated_files
