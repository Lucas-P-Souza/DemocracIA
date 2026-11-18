from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from democracia.classify.dataset import load_indexed_chunks
from democracia.game.engine import GameQuestion
from democracia.game.excerpts import (
    extract_excerpt,
    is_non_proposal_section,
    render_full_text,
    section_headings,
)
from democracia.game.masking import EntityMasker, GameDenylist, matching_form
from democracia.schemas import Chunk
from democracia.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "data" / "game" / "questions.json"
OTHERS_THEME = "others"
# Ranking caps the marker count so long bulleted lists do not crowd out prose proposals.
_RANKING_SCORE_CAP = 3
_DEEPEST_HEADING_WEIGHT = 3


@dataclass(frozen=True)
class Excerpt:
    chunk: Chunk
    text: str
    proposal_score: int
    theme: str


@dataclass
class GameBuildResult:
    questions: list[GameQuestion]
    target_per_candidate: int
    eligible_per_candidate: dict[str, int]
    rejections: Counter[str] = field(default_factory=Counter)


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_candidate_configs(path: Path | None = None) -> list[dict[str, Any]]:
    data = _read_yaml(path or PROJECT_ROOT / "config" / "candidates.yaml")
    return list(data.get("candidates", []))


def load_theme_configs(path: Path | None = None) -> list[dict[str, Any]]:
    data = _read_yaml(path or PROJECT_ROOT / "config" / "themes.yaml")
    return list(data.get("themes", []))


def load_game_denylist(path: Path | None = None) -> GameDenylist:
    return GameDenylist.from_mapping(
        _read_yaml(path or PROJECT_ROOT / "config" / "game_denylist.yaml")
    )


@lru_cache(maxsize=1024)
def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    form = matching_form(keyword)
    variants = {form, form + "s", form + "es"}
    if form.endswith("l"):
        variants.add(form[:-1] + "is")
    if form.endswith("ao"):
        variants.update({form[:-2] + "oes", form[:-2] + "aes"})
    alternatives = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")


def _keyword_hits(text: str, keywords: Iterable[str]) -> list[int]:
    form = matching_form(text)
    return [m.start() for kw in keywords for m in _keyword_pattern(kw).finditer(form)]


def resolve_theme(text: str, section_path: str, themes: list[dict[str, Any]]) -> str:
    """Pick a theme by whole-word keyword matching on normalized text.

    A keyword in the deepest section heading weighs `_DEEPEST_HEADING_WEIGHT` times a
    keyword in a parent heading or in the excerpt. Ties go to the theme with more heading
    hits, then to the one mentioned first in the excerpt; an excerpt that matches no
    keyword is labelled "others".
    """
    headings = section_headings(section_path)
    deepest = headings[-1] if headings else ""
    parents = " ".join(headings[:-1])
    scores: dict[str, tuple[int, int, int]] = {}
    for theme in themes:
        theme_id = theme.get("id", OTHERS_THEME)
        if theme_id == OTHERS_THEME:
            continue
        keywords = theme.get("keywords", [])
        body_hits = _keyword_hits(text, keywords)
        heading_weight = _DEEPEST_HEADING_WEIGHT * len(_keyword_hits(deepest, keywords)) + len(
            _keyword_hits(parents, keywords)
        )
        if heading_weight or body_hits:
            first_mention = min(body_hits, default=len(text))
            scores[theme_id] = (heading_weight + len(body_hits), heading_weight, -first_mention)
    if not scores:
        return OTHERS_THEME
    return max(scores, key=lambda tid: scores[tid])


def _to_question(excerpt: Excerpt, candidate_meta: dict[str, Any]) -> GameQuestion:
    chunk = excerpt.chunk
    return GameQuestion(
        id=f"q_{chunk.chunk_id}",
        masked_text=excerpt.text,
        original_text=render_full_text(chunk.text),
        correct_candidate=chunk.candidate,
        theme=excerpt.theme,
        source={
            "chunk_id": chunk.chunk_id,
            "page": chunk.start_page,
            "end_page": chunk.end_page,
            "section": " > ".join(section_headings(chunk.section_path)),
            "candidate_name": candidate_meta.get("ballot_name", candidate_meta.get("name")),
            "party": candidate_meta.get("party_acronym", ""),
            "url": candidate_meta.get("source_url", ""),
        },
        approved=True,
    )


def _pick_diverse(pool: list[Excerpt], count: int, rng: random.Random) -> list[Excerpt]:
    ranked = sorted(pool, key=lambda e: (-min(e.proposal_score, _RANKING_SCORE_CAP), rng.random()))
    by_theme: dict[str, list[Excerpt]] = {}
    for excerpt in ranked:
        by_theme.setdefault(excerpt.theme, []).append(excerpt)

    chosen: list[Excerpt] = []
    while len(chosen) < count and any(by_theme.values()):
        for theme_pool in by_theme.values():
            if theme_pool and len(chosen) < count:
                chosen.append(theme_pool.pop(0))
    return chosen


def collect_excerpts(
    chunks: Iterable[Chunk],
    candidates: list[dict[str, Any]],
    themes: list[dict[str, Any]],
    denylist: GameDenylist,
    rejections: Counter[str],
) -> dict[str, list[Excerpt]]:
    pools: dict[str, list[Excerpt]] = {c["slug"]: [] for c in candidates}
    masker = EntityMasker(candidates, denylist.mask_exempt_terms)
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.candidate not in pools:
            continue
        if chunk.chunk_type == "table":
            rejections["table"] += 1
            continue
        if is_non_proposal_section(chunk.section_path):
            rejections["non_proposal_section"] += 1
            continue
        passage = extract_excerpt(chunk.text, chunk.candidate, masker, denylist, rejections)
        if passage is None:
            continue
        key = matching_form(passage.text)
        if key in seen:
            rejections["duplicate"] += 1
            continue
        seen.add(key)
        theme = resolve_theme(passage.text, chunk.section_path, themes)
        pools[chunk.candidate].append(Excerpt(chunk, passage.text, passage.score, theme))
    return pools


def assemble_game_questions(
    chunks: Iterable[Chunk],
    candidates: list[dict[str, Any]],
    themes: list[dict[str, Any]],
    denylist: GameDenylist,
    target_per_candidate: int,
    seed: int = 42,
) -> GameBuildResult:
    """Extract, filter and balance game questions.

    Every candidate gets exactly the same number of questions: the target is lowered to the
    smallest eligible pool rather than letting any candidate be over-represented.
    """
    rejections: Counter[str] = Counter()
    pools = collect_excerpts(chunks, candidates, themes, denylist, rejections)

    eligible = {slug: len(pool) for slug, pool in pools.items()}
    empty = sorted(slug for slug, count in eligible.items() if count == 0)
    if empty:
        raise ValueError(f"No eligible game excerpts for candidates: {', '.join(empty)}")

    target = min(target_per_candidate, *eligible.values())
    if target < target_per_candidate:
        logger.warning(
            "Lowering questions per candidate from %d to %d (smallest pool: %s)",
            target_per_candidate,
            target,
            min(eligible, key=lambda slug: eligible[slug]),
        )

    rng = random.Random(seed)
    meta = {c["slug"]: c for c in candidates}
    questions = [
        _to_question(excerpt, meta[slug])
        for slug, pool in pools.items()
        for excerpt in _pick_diverse(pool, target, rng)
    ]
    rng.shuffle(questions)
    return GameBuildResult(questions, target, eligible, rejections)


def build_game_questions(
    output_path: Path | None = None,
    target_per_candidate: int = 16,
    seed: int = 42,
) -> list[GameQuestion]:
    chunks = load_indexed_chunks()
    if not chunks:
        raise FileNotFoundError("No indexed chunks found; run the indexing step first.")

    result = assemble_game_questions(
        chunks,
        load_candidate_configs(),
        load_theme_configs(),
        load_game_denylist(),
        target_per_candidate,
        seed,
    )
    output_path = output_path or DEFAULT_QUESTIONS_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [q.model_dump() for q in result.questions]
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Generated %d game questions (%d per candidate) at %s; rejections: %s",
        len(result.questions),
        result.target_per_candidate,
        output_path,
        dict(result.rejections),
    )
    return result.questions


def load_game_questions(file_path: Path | None = None) -> list[GameQuestion]:
    data = json.loads((file_path or DEFAULT_QUESTIONS_PATH).read_text(encoding="utf-8"))
    return [GameQuestion.model_validate(item) for item in data]
