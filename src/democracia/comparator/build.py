from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from democracia.generation.llm_client import LLMClient, get_llm_client
from democracia.generation.pipeline import answer
from democracia.generation.prompts import PROMPT_VERSION
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.schemas import Answer
from democracia.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

EXCLUDED_THEMES = frozenset({"others"})
MAX_STATEMENTS_PER_CELL = 3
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


def load_comparator_themes() -> list[dict[str, Any]]:
    return [t for t in load_themes() if t.get("id") not in EXCLUDED_THEMES]


def index_fingerprint() -> str:
    """Hash of the indexed chunk IDs; comparisons built on another index are stale."""
    chunks_file = settings.index_dir / "chunks.jsonl"
    if not chunks_file.exists():
        raise FileNotFoundError(f"Index not found: {chunks_file}. Run the index command first.")
    ids = sorted(json.loads(line)["chunk_id"] for line in chunks_file.open(encoding="utf-8"))
    return hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()[:12]


def _is_current(path: Path, fingerprint: str) -> bool:
    if not path.exists():
        return False
    data = load_comparison(path.stem)
    return bool(
        data
        and data.get("index_fingerprint") == fingerprint
        and data.get("prompt_version") == PROMPT_VERSION
        and data.get("gate_threshold") == settings.gate_threshold
    )


def _theme_question(theme: dict[str, Any]) -> str:
    name = theme.get("name", theme["id"])
    description = theme.get("description", "")
    return f"Quais as propostas do plano de governo para {name}? Escopo: {description}"


def _build_cell(candidate: dict[str, Any], result: Answer) -> dict[str, Any]:
    statements = result.verified_statements[:MAX_STATEMENTS_PER_CELL]
    cited_ids = {c.chunk_id for s in statements for c in s.citations}
    sources = [
        {
            "chunk_id": item.chunk.chunk_id,
            "page": item.chunk.start_page,
            "end_page": item.chunk.end_page,
            "section": item.chunk.section_path,
            "text": item.chunk.text,
        }
        for item in result.sources
        if item.chunk.chunk_id in cited_ids
    ]
    return {
        "candidate_name": candidate.get("ballot_name") or candidate.get("name"),
        "party": candidate.get("party_acronym"),
        "covered": bool(statements),
        "status": "covered" if statements else result.abstain_code,
        "status_message": None if statements else UNCOVERED_MESSAGES.get(result.abstain_code or ""),
        "statements": [s.model_dump() for s in statements],
        "sources": sources,
    }


def build_comparisons(
    theme_id: str | None = None,
    force: bool = False,
    client: LLMClient | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> dict[str, Path]:
    """Precompute theme x candidate cells through the chatbot answer pipeline.

    Each cell goes through the same relevance gate, literal citation verification and
    post-generation filters as the chatbot. Uncovered cells record why (`status`), so the
    UI can tell "no proposal found" apart from "could not verify". Files built on another
    index, prompt version or gate threshold are rebuilt.
    """
    output_dir = PROJECT_ROOT / "data" / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    themes = load_comparator_themes()
    if theme_id:
        themes = [t for t in themes if t.get("id") == theme_id]
    candidates = load_candidates()
    fingerprint = index_fingerprint()

    llm = client or get_llm_client(component="comparator")
    own_embedder = embedder is None
    own_reranker = reranker is None
    shared_embedder = embedder or Embedder(settings.embed_model, device="cpu", fp16=False)
    shared_reranker = reranker or Reranker(settings.rerank_model, device="cuda", fp16=True)

    generated_files: dict[str, Path] = {}
    try:
        for theme in themes:
            tid = theme["id"]
            target_path = output_dir / f"{tid}.json"
            if not force and _is_current(target_path, fingerprint):
                logger.info("Comparison for '%s' is up to date; skipping.", tid)
                generated_files[tid] = target_path
                continue

            question = _theme_question(theme)
            cells = {
                cand["slug"]: _build_cell(
                    cand,
                    answer(
                        question=question,
                        candidates=[cand["slug"]],
                        client=llm,
                        embedder=shared_embedder,
                        reranker=shared_reranker,
                    ),
                )
                for cand in candidates
            }
            payload = {
                "theme": tid,
                "theme_name": theme.get("name", tid),
                "description": theme.get("description", ""),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "model": getattr(llm, "model", settings.llm_model),
                "prompt_version": PROMPT_VERSION,
                "gate_threshold": settings.gate_threshold,
                "index_fingerprint": fingerprint,
                "candidates": cells,
            }
            target_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            covered = sum(cell["covered"] for cell in cells.values())
            logger.info("Comparison '%s': %d/%d candidates covered.", tid, covered, len(cells))
            generated_files[tid] = target_path
    finally:
        if own_embedder:
            shared_embedder.unload()
        if own_reranker:
            shared_reranker.unload()

    return generated_files
