from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from democracia.comparator import build_comparisons, load_comparison
from democracia.generation.llm_client import FakeLLMClient
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement

THEMES = [
    {"id": "health", "name": "Saúde", "description": "Acesso ao SUS e atenção primária"},
    {"id": "others", "name": "Outros", "description": "Temas diversos"},
]
CANDIDATES = [
    {
        "slug": "lula",
        "name": "Luiz Inácio Lula da Silva",
        "ballot_name": "Lula",
        "party_acronym": "PT",
    },
    {
        "slug": "zema",
        "name": "Romeu Zema Neto",
        "ballot_name": "Romeu Zema",
        "party_acronym": "NOVO",
    },
]


def _retrieved(chunk_id: str, text: str, candidate: str, score: float) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate=candidate,
        party="PT",
        start_page=5,
        end_page=6,
        section_path="Saúde > Atenção Básica",
        chunk_type="text",
        text=text,
        token_count=30,
    )
    return RetrievedChunk(chunk=chunk, rerank_score=score)


def _fake_search(query: str, candidates: list[str], **_: Any) -> dict[str, list[RetrievedChunk]]:
    results = {
        "lula": [
            _retrieved(
                "chunk_lula_saude",
                "Construiremos vinte novas Unidades Básicas de Saúde integradas na região.",
                "lula",
                0.88,
            )
        ],
        "zema": [_retrieved("chunk_zema_misc", "Texto sem relação com saúde.", "zema", 0.01)],
    }
    return {slug: results[slug] for slug in candidates}


def _lula_answer() -> str:
    return GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Lula propõe construir 20 novas Unidades Básicas de Saúde.",
                citations=[
                    Citation(
                        chunk_id="chunk_lula_saude",
                        literal_excerpt="construiremos vinte novas Unidades Básicas de Saúde",
                    )
                ],
            )
        ],
    ).model_dump_json()


@pytest.fixture
def comparator_env(tmp_path: Path):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "chunks.jsonl").write_text(
        json.dumps({"chunk_id": "chunk_lula_saude"}) + "\n", encoding="utf-8"
    )
    with (
        patch("democracia.comparator.build.PROJECT_ROOT", tmp_path),
        patch("democracia.comparator.build.load_themes", return_value=THEMES),
        patch("democracia.comparator.build.load_candidates", return_value=CANDIDATES),
        patch("democracia.generation.pipeline.search", side_effect=_fake_search),
        patch("democracia.generation.pipeline._load_candidates_metadata", return_value=CANDIDATES),
        patch.object(type(_settings()), "index_dir", property(lambda self: index_dir)),
    ):
        yield tmp_path


def _settings():
    from democracia.settings import settings

    return settings


class _ConstantEmbedder:
    def encode_query(self, text: str) -> np.ndarray:
        return np.full(4, 0.5)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.full((len(texts), 4), 0.5)

    def unload(self) -> None:
        return None


def _build(client: FakeLLMClient, force: bool = False) -> dict[str, Path]:
    return build_comparisons(
        client=client,
        embedder=_ConstantEmbedder(),  # type: ignore[arg-type]
        reranker=object(),  # type: ignore[arg-type]
        force=force,
    )


def test_build_comparisons_runs_cells_through_answer_pipeline(comparator_env: Path) -> None:
    files = _build(FakeLLMClient(responses=[_lula_answer()]))

    assert set(files) == {"health"}
    data = json.loads(files["health"].read_text(encoding="utf-8"))
    lula, zema = data["candidates"]["lula"], data["candidates"]["zema"]

    assert lula["covered"] is True
    assert lula["status"] == "covered"
    assert lula["statements"][0]["citations"][0]["literal_excerpt"] == (
        "Construiremos vinte novas Unidades Básicas de Saúde"
    )
    assert [s["chunk_id"] for s in lula["sources"]] == ["chunk_lula_saude"]
    assert lula["sources"][0]["end_page"] == 6

    assert zema["covered"] is False
    assert zema["status"] == "below_relevance_gate"
    assert zema["status_message"]
    assert data["index_fingerprint"]
    assert load_comparison("health") is not None


def test_build_comparisons_records_why_a_cell_is_not_covered(comparator_env: Path) -> None:
    fabricated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Lula propõe privatizar o SUS.",
                citations=[
                    Citation(
                        chunk_id="chunk_lula_saude",
                        literal_excerpt="privatizaremos integralmente o Sistema Único de Saúde",
                    )
                ],
            )
        ],
    ).model_dump_json()

    files = _build(FakeLLMClient(responses=[fabricated]))
    lula = json.loads(files["health"].read_text(encoding="utf-8"))["candidates"]["lula"]

    assert lula["covered"] is False
    assert lula["status"] == "no_verified_statements"
    assert lula["statements"] == []


def test_build_comparisons_skips_current_files_and_rebuilds_stale_ones(
    comparator_env: Path,
) -> None:
    first = FakeLLMClient(responses=[_lula_answer()])
    _build(first)
    assert len(first.calls) == 1

    unchanged = FakeLLMClient(responses=[_lula_answer()])
    _build(unchanged)
    assert unchanged.calls == []

    chunks_file = comparator_env / "index" / "chunks.jsonl"
    chunks_file.write_text(
        chunks_file.read_text(encoding="utf-8") + json.dumps({"chunk_id": "new_chunk"}) + "\n",
        encoding="utf-8",
    )
    reindexed = FakeLLMClient(responses=[_lula_answer()])
    _build(reindexed)
    assert len(reindexed.calls) == 1


def test_build_comparisons_caps_statements_and_lists_only_cited_sources(
    comparator_env: Path,
) -> None:
    proposals = [
        ("Construiremos vinte novas Unidades Básicas de Saúde", "20 novas UBS"),
        ("integradas na região", "integração regional das UBS"),
        ("Unidades Básicas de Saúde integradas", "UBS integradas"),
        ("vinte novas Unidades Básicas", "vinte unidades novas"),
    ]
    many = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text=f"Lula propõe {label}.",
                citations=[Citation(chunk_id="chunk_lula_saude", literal_excerpt=excerpt)],
            )
            for excerpt, label in proposals
        ],
    ).model_dump_json()

    files = _build(FakeLLMClient(responses=[many]))
    lula = json.loads(files["health"].read_text(encoding="utf-8"))["candidates"]["lula"]

    assert len(lula["statements"]) == 3
    assert [s["chunk_id"] for s in lula["sources"]] == ["chunk_lula_saude"]
    assert "discard_reasons" in lula


def test_build_comparisons_rebuilds_when_theme_question_changes(comparator_env: Path) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]))

    edited = [{**THEMES[0], "description": "Atenção primária e saúde mental"}, THEMES[1]]
    with patch("democracia.comparator.build.load_themes", return_value=edited):
        client = FakeLLMClient(responses=[_lula_answer()])
        _build(client)

    assert len(client.calls) == 1


def test_build_comparisons_rejects_unknown_or_excluded_theme(comparator_env: Path) -> None:
    with pytest.raises(ValueError):
        build_comparisons(theme_id="others", client=FakeLLMClient())


def test_build_comparisons_uses_the_comparator_model_by_default(comparator_env: Path) -> None:
    from democracia.settings import settings

    fake = FakeLLMClient(responses=[_lula_answer()])
    with patch("democracia.comparator.build.get_llm_client", return_value=fake) as factory:
        build_comparisons(embedder=_ConstantEmbedder(), reranker=object())  # type: ignore[arg-type]

    factory.assert_called_once_with(component="comparator", model=settings.comparator_model)


def test_load_candidates_keeps_config_order_without_registration_status() -> None:
    from democracia.comparator.build import load_candidates

    candidates = load_candidates()
    assert [c["slug"] for c in candidates[:3]] == ["lula", "flavio-bolsonaro", "zema"]
    assert all("status" not in c and "status_note" not in c for c in candidates)
    assert candidates[0]["ballot_name"] == "Lula"
