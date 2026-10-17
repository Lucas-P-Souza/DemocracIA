from __future__ import annotations

import json
from unittest.mock import patch

from democracia.comparator import build_comparisons, load_comparison
from democracia.generation.llm_client import FakeLLMClient
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement


def _make_candidate_chunk(chunk_id: str, text: str, candidate: str = "lula") -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate=candidate,
        party="PT",
        start_page=5,
        end_page=5,
        section_path="Saúde / Atenção Básica",
        chunk_type="text",
        text=text,
        token_count=30,
    )
    return RetrievedChunk(chunk=chunk, rerank_score=0.88)


def test_build_comparisons_with_fake_client(tmp_path) -> None:
    chunk_text = "Construiremos vinte novas Unidades Básicas de Saúde integradas na região."
    mock_retrieved = _make_candidate_chunk("chunk_saude_01", chunk_text, "lula")

    gen_answer = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Construção de novas Unidades Básicas de Saúde integradas.",
                citations=[
                    Citation(
                        chunk_id="chunk_saude_01",
                        literal_excerpt="construiremos vinte novas Unidades Básicas de Saúde",
                    )
                ],
            )
        ],
    )
    fake_client = FakeLLMClient(responses=[gen_answer.model_dump_json()])
    theme_mock = [{"id": "health", "name": "Saúde", "description": "Acesso ao SUS"}]
    cand_mock = [{"slug": "lula", "name": "Lula", "party_acronym": "PT"}]

    with (
        patch("democracia.comparator.build.PROJECT_ROOT", tmp_path),
        patch("democracia.comparator.build.load_themes", return_value=theme_mock),
        patch("democracia.comparator.build.load_candidates", return_value=cand_mock),
        patch("democracia.comparator.build.search", return_value={"lula": [mock_retrieved]}),
    ):
        files = build_comparisons(theme_id="health", client=fake_client)

        assert "health" in files
        out_path = files["health"]
        assert out_path.exists()

        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["theme"] == "health"
        assert "lula" in data["candidates"]
        assert data["candidates"]["lula"]["covered"] is True
        assert len(data["candidates"]["lula"]["statements"]) == 1

        loaded = load_comparison("health")
        assert loaded is not None
        assert loaded["theme"] == "health"
