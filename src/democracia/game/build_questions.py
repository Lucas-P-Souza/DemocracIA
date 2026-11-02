from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import yaml

from democracia.classify.dataset import load_indexed_chunks
from democracia.game.engine import GameQuestion
from democracia.game.masking import has_identity_leak, mask_entities
from democracia.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)


def load_candidate_configs() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "config" / "candidates.yaml"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("candidates", [])


def load_theme_configs() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "config" / "themes.yaml"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("themes", [])


def resolve_theme_from_text(
    text: str, section: str, themes: list[dict[str, Any]], fallback: str | None = None
) -> str:
    combined = f"{section} {text}".lower()
    best_theme = fallback or "others"
    max_matches = 0

    for item in themes:
        theme_id = item.get("id", "others")
        keywords = item.get("keywords", [])
        matches = sum(1 for kw in keywords if kw.lower() in combined)
        if matches > max_matches:
            max_matches = matches
            best_theme = theme_id

    return best_theme


def clean_proposal_text(text: str) -> str:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    cleaned_lines = []
    for line in lines:
        if line.startswith("#"):
            line = line.lstrip("#").strip()
        if line:
            cleaned_lines.append(line)
    return "\n\n".join(cleaned_lines)


def build_game_questions(
    output_path: Path | None = None,
    target_per_candidate: int = 16,
    seed: int = 42,
) -> list[GameQuestion]:
    if output_path is None:
        output_path = PROJECT_ROOT / "data" / "game" / "questions.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    candidates = load_candidate_configs()
    themes = load_theme_configs()
    chunks = load_indexed_chunks()

    if not chunks:
        logger.warning("No chunks available to build game questions.")
        return []

    candidate_meta_map = {c["slug"]: c for c in candidates}
    candidate_pools: dict[str, list[GameQuestion]] = {c["slug"]: [] for c in candidates}

    for c in chunks:
        cand_slug = c.candidate
        if cand_slug not in candidate_pools:
            continue
        if c.chunk_type == "table":
            continue
        if not (30 <= c.token_count <= 330):
            continue

        raw_text = clean_proposal_text(c.text)
        if len(raw_text) < 40:
            continue

        masked_text = mask_entities(raw_text, candidates)
        if has_identity_leak(masked_text):
            continue

        theme_id = resolve_theme_from_text(
            raw_text, c.section_path, themes, fallback=c.theme or "others"
        )
        cand_meta = candidate_meta_map.get(cand_slug, {})
        source_info = {
            "chunk_id": c.chunk_id,
            "page": c.start_page,
            "section": c.section_path,
            "candidate_name": cand_meta.get("ballot_name", cand_meta.get("name", cand_slug)),
            "party": cand_meta.get("party_acronym", c.party),
            "url": cand_meta.get("source_url", ""),
        }

        question = GameQuestion(
            id=f"q_{c.chunk_id}",
            masked_text=masked_text,
            original_text=raw_text,
            correct_candidate=cand_slug,
            theme=theme_id,
            source=source_info,
            approved=True,
        )
        candidate_pools[cand_slug].append(question)

    rng = random.Random(seed)
    selected_questions: list[GameQuestion] = []

    for _cand_slug, pool in candidate_pools.items():
        rng.shuffle(pool)
        by_theme: dict[str, list[GameQuestion]] = {}
        for q in pool:
            by_theme.setdefault(q.theme, []).append(q)

        chosen: list[GameQuestion] = []
        theme_keys = list(by_theme.keys())
        rng.shuffle(theme_keys)

        while len(chosen) < target_per_candidate:
            added = False
            for tid in theme_keys:
                if by_theme[tid] and len(chosen) < target_per_candidate:
                    chosen.append(by_theme[tid].pop())
                    added = True
            if not added:
                break

        selected_questions.extend(chosen)

    rng.shuffle(selected_questions)

    payload = [q.model_dump() for q in selected_questions]
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Generated %d approved game questions at %s", len(selected_questions), output_path)

    return selected_questions


def load_game_questions(file_path: Path | None = None) -> list[GameQuestion]:
    if file_path is None:
        file_path = PROJECT_ROOT / "data" / "game" / "questions.json"
    if not file_path.exists():
        return []

    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [GameQuestion.model_validate(item) for item in data]
    except Exception as exc:
        logger.warning("Failed to load questions from %s: %s", file_path, exc)

    return []
