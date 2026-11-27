from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from democracia.comparator import build_comparisons, load_comparison
from democracia.comparator.build import StaleComparisonError, retrieval_files_fingerprint
from democracia.comparator.extraction import drop_off_theme, theme_terms
from democracia.generation.llm_client import FakeLLMClient
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement
from democracia.settings import settings

THEMES = [
    {
        "id": "health",
        "name": "Saúde",
        "description": "Acesso ao SUS, atenção primária e vacinação",
        "keywords": ["sus", "hospital", "vacina", "ubs"],
    },
    {"id": "others", "name": "Outros", "description": "Temas diversos", "keywords": []},
]
CANDIDATES = [
    {
        "slug": "lula",
        "name": "Luiz Inácio Lula da Silva",
        "ballot_name": "Lula",
        "party_acronym": "PT",
        "aliases": ["Lula da Silva"],
    },
    {
        "slug": "zema",
        "name": "Romeu Zema Neto",
        "ballot_name": "Romeu Zema",
        "party_acronym": "NOVO",
        "aliases": ["Zema"],
    },
]
THIRD_CANDIDATE = {
    "slug": "ciro-gomes",
    "name": "Ciro Ferreira Gomes",
    "ballot_name": "Ciro Gomes",
    "party_acronym": "PDT",
    "aliases": ["Ciro"],
}
UBS_TEXT = "Construiremos vinte novas Unidades Básicas de Saúde integradas na região."
VACCINE_TEXT = "Ampliaremos a oferta de vacina contra a dengue em todas as unidades do SUS."


def _retrieved(chunk_id: str, text: str, candidate: str, score: float) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate=candidate,
        party="PT",
        start_page=5,
        end_page=6,
        section_path="Infraestrutura > Serviços Públicos",
        chunk_type="text",
        text=text,
        token_count=30,
    )
    return RetrievedChunk(chunk=chunk, rerank_score=score)


def _lula_pool() -> list[RetrievedChunk]:
    fillers = [
        _retrieved(
            f"lula_fiscal_{i}",
            "Manteremos o arcabouço fiscal e a meta de resultado.",
            "lula",
            0.3 - i / 100,
        )
        for i in range(6)
    ]
    return [
        _retrieved("chunk_lula_saude", UBS_TEXT, "lula", 0.88),
        *fillers,
        _retrieved("chunk_lula_vacina", VACCINE_TEXT, "lula", 0.02),
    ]


POOLS: dict[str, list[RetrievedChunk]] = {}


class _SearchSpy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        queries: Sequence[str],
        query_embeddings: Sequence[Sequence[float]],
        rerank_query: str,
        candidate: str,
        reranker: Any,
        k: int | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {"queries": list(queries), "rerank_query": rerank_query, "candidate": candidate}
        )
        return [item.model_copy(deep=True) for item in POOLS.get(candidate, [])]


def _answer(text: str, chunk_id: str, excerpt: str) -> str:
    return GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(text=text, citations=[Citation(chunk_id=chunk_id, literal_excerpt=excerpt)])
        ],
    ).model_dump_json()


def _lula_answer() -> str:
    return _answer(
        "Lula propõe construir 20 novas Unidades Básicas de Saúde.",
        "chunk_lula_saude",
        "construiremos vinte novas Unidades Básicas de Saúde",
    )


NO_BASE = json.dumps({"no_base": True, "statements": []})


@pytest.fixture
def comparator_env(tmp_path: Path):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / "chunks.jsonl").write_text(
        json.dumps({"chunk_id": "chunk_lula_saude"}) + "\n", encoding="utf-8"
    )
    POOLS.clear()
    POOLS["lula"] = _lula_pool()
    POOLS["zema"] = [_retrieved("chunk_zema_misc", "Texto sem relação com saúde.", "zema", 0.01)]
    spy = _SearchSpy()
    with (
        patch("democracia.comparator.build.PROJECT_ROOT", tmp_path),
        patch("democracia.comparator.build.load_themes", return_value=THEMES),
        patch("democracia.comparator.build.load_candidates", return_value=CANDIDATES),
        patch("democracia.comparator.build.multi_query_search", side_effect=spy),
        patch.object(type(settings), "index_dir", property(lambda self: index_dir)),
    ):
        yield spy


class _ConstantEmbedder:
    def encode_query(self, text: str) -> np.ndarray:
        return np.full(4, 0.5)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.full((len(texts), 4), 0.5)

    def unload(self) -> None:
        return None


class _UnusedReranker:
    def unload(self) -> None:
        return None


def _build(client: FakeLLMClient, force: bool = False, **kwargs: Any) -> dict[str, Path]:
    return build_comparisons(
        client=client,
        embedder=_ConstantEmbedder(),  # type: ignore[arg-type]
        reranker=_UnusedReranker(),  # type: ignore[arg-type]
        force=force,
        **kwargs,
    )


def _cells(files: dict[str, Path]) -> dict[str, Any]:
    return json.loads(files["health"].read_text(encoding="utf-8"))["candidates"]


def test_cells_use_theme_queries_for_retrieval_and_a_short_question(
    comparator_env: _SearchSpy,
) -> None:
    client = FakeLLMClient(responses=[_lula_answer(), NO_BASE, NO_BASE])
    files = _build(client)

    lula_call = next(c for c in comparator_env.calls if c["candidate"] == "lula")
    assert lula_call["queries"] == [
        "Saúde",
        "Acesso ao SUS, atenção primária e vacinação",
        "sus hospital vacina ubs",
    ]
    assert lula_call["rerank_query"] == "Saúde: sus, hospital, vacina, ubs"

    prompt = client.calls[0][-1]["content"]
    assert "PERGUNTA: Quais são as propostas de Lula para Saúde?" in prompt
    assert "ITENS DO ESCOPO DO TEMA: Acesso ao SUS, atenção primária e vacinação" in prompt
    assert "chunk_lula_vacina" not in prompt

    lula = _cells(files)["lula"]
    assert lula["status"] == "covered"
    assert lula["attempts"] == 1
    assert lula["statements"][0]["citations"][0]["literal_excerpt"] == (
        "Construiremos vinte novas Unidades Básicas de Saúde"
    )
    assert [s["chunk_id"] for s in lula["sources"]] == ["chunk_lula_saude"]
    assert lula["sources"][0]["end_page"] == 6
    assert "diagnostics" not in lula
    assert load_comparison("health") is not None


def test_low_scoring_cells_still_reach_the_model_without_a_comparator_gate(
    comparator_env: _SearchSpy,
) -> None:
    client = FakeLLMClient(responses=[_lula_answer(), NO_BASE, NO_BASE])
    zema = _cells(_build(client))["zema"]

    assert len(client.calls) == 2
    assert zema["status"] == "model_found_no_basis"
    assert zema["status_message"]
    assert zema["attempts"] == 1


def test_comparator_gate_blocks_cells_without_calling_the_model(
    comparator_env: _SearchSpy,
) -> None:
    client = FakeLLMClient(responses=[_lula_answer()])
    with patch.object(settings, "comparator_gate_threshold", 0.5):
        cells = _cells(_build(client))

    assert len(client.calls) == 1
    assert cells["zema"]["status"] == "below_relevance_gate"
    assert cells["zema"]["diagnostics"]["attempts"] == []
    assert cells["lula"]["covered"] is True


def test_retry_reads_the_next_chunks_after_a_refusal(comparator_env: _SearchSpy) -> None:
    vaccine = _answer(
        "Lula pretende ampliar a oferta de vacina contra a dengue.",
        "chunk_lula_vacina",
        "Ampliaremos a oferta de vacina contra a dengue",
    )
    client = FakeLLMClient(responses=[NO_BASE, vaccine, NO_BASE, NO_BASE])
    lula = _cells(_build(client, cells={"health": ["lula"]}))["lula"]

    retry_prompt = client.calls[1][-1]["content"]
    assert "chunk_lula_vacina" in retry_prompt
    assert "chunk_lula_saude" not in retry_prompt
    assert lula["status"] == "covered"
    assert lula["attempts"] == 2
    assert [s["chunk_id"] for s in lula["sources"]] == ["chunk_lula_vacina"]


def test_uncovered_cells_store_retrieval_and_attempt_diagnostics(
    comparator_env: _SearchSpy,
) -> None:
    fabricated = _answer(
        "Lula propõe privatizar o SUS.",
        "chunk_lula_saude",
        "privatizaremos integralmente o Sistema Único de Saúde",
    )
    client = FakeLLMClient(responses=[fabricated, NO_BASE])
    lula = _cells(_build(client, cells={"health": ["lula"]}))["lula"]

    assert lula["covered"] is False
    assert lula["status"] == "no_verified_statements"
    assert lula["discard_reasons"] == {"unverified_citation": 1}
    diagnostics = lula["diagnostics"]
    assert diagnostics["pool_size"] == 8
    assert diagnostics["retrieved"][0] == {
        "chunk_id": "chunk_lula_saude",
        "page": 5,
        "rerank_score": 0.88,
    }
    first, second = diagnostics["attempts"]
    assert first["outcome"] == "statements"
    assert first["discard_reasons"] == {"unverified_citation": 1}
    assert len(first["chunk_ids"]) == settings.comparator_context_k
    assert second == {
        "chunk_ids": ["chunk_lula_vacina", "lula_fiscal_3", "lula_fiscal_4", "lula_fiscal_5"],
        "outcome": "no_base",
        "discard_reasons": {},
    }


def test_statements_outside_the_neutral_form_are_discarded(comparator_env: _SearchSpy) -> None:
    client = FakeLLMClient(
        responses=[
            _answer(
                "Lula determina a construção de vinte Unidades Básicas de Saúde.",
                "chunk_lula_saude",
                "construiremos vinte novas Unidades Básicas de Saúde",
            ),
            NO_BASE,
        ]
    )
    lula = _cells(_build(client, cells={"health": ["lula"]}))["lula"]

    assert lula["status"] == "no_verified_statements"
    assert lula["discard_reasons"] == {"statement_form": 1}


def test_statement_openings_are_normalized_to_the_ballot_name(comparator_env: _SearchSpy) -> None:
    client = FakeLLMClient(
        responses=[
            _answer(
                "Lula da Silva propoe construir 20 novas Unidades Básicas de Saúde.",
                "chunk_lula_saude",
                "construiremos vinte novas Unidades Básicas de Saúde",
            )
        ]
    )
    lula = _cells(_build(client, cells={"health": ["lula"]}))["lula"]

    assert lula["statements"][0]["text"] == (
        "Lula propõe construir 20 novas Unidades Básicas de Saúde."
    )


def test_build_caps_statements_and_lists_only_cited_sources(comparator_env: _SearchSpy) -> None:
    proposals = [
        ("Construiremos vinte novas Unidades Básicas de Saúde", "20 novas UBS"),
        ("Unidades Básicas de Saúde integradas na região", "integração regional das UBS"),
        ("Unidades Básicas de Saúde integradas", "UBS integradas"),
        ("novas Unidades Básicas de Saúde", "vinte unidades novas"),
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

    lula = _cells(_build(FakeLLMClient(responses=[many]), cells={"health": ["lula"]}))["lula"]

    assert len(lula["statements"]) == 3
    assert [s["chunk_id"] for s in lula["sources"]] == ["chunk_lula_saude"]


def test_build_restricted_to_some_cells_writes_to_the_given_directory(
    comparator_env: _SearchSpy, tmp_path: Path
) -> None:
    output_dir = tmp_path / "regression"
    files = _build(
        FakeLLMClient(responses=[_lula_answer()]), cells={"health": ["lula"]}, output_dir=output_dir
    )

    assert files["health"].parent == output_dir
    assert set(_cells(files)) == {"lula"}
    assert [c["candidate"] for c in comparator_env.calls] == ["lula"]


def test_build_rejects_cells_for_unknown_themes(comparator_env: _SearchSpy) -> None:
    with pytest.raises(ValueError):
        _build(FakeLLMClient(), cells={"others": ["lula"]})


def test_build_skips_current_files_and_rebuilds_stale_ones(comparator_env: _SearchSpy) -> None:
    first = FakeLLMClient(responses=[_lula_answer(), NO_BASE, NO_BASE])
    _build(first)
    assert len(first.calls) == 2

    unchanged = FakeLLMClient()
    _build(unchanged)
    assert unchanged.calls == []

    chunks_file = settings.index_dir / "chunks.jsonl"
    chunks_file.write_text(
        chunks_file.read_text(encoding="utf-8") + json.dumps({"chunk_id": "new_chunk"}) + "\n",
        encoding="utf-8",
    )
    reindexed = FakeLLMClient(responses=[_lula_answer()])
    _build(reindexed)
    assert len(reindexed.calls) == 2


def test_retrieval_fingerprint_ignores_the_vector_store_database(tmp_path: Path) -> None:
    segment = tmp_path / "chroma" / "segment"
    segment.mkdir(parents=True)
    (segment / "data_level0.bin").write_bytes(b"vectors")
    (tmp_path / "bm25_lula.pkl").write_bytes(b"bm25")
    (tmp_path / "chunks.jsonl").write_text('{"chunk_id": "a"}\n', encoding="utf-8")
    database = tmp_path / "chroma" / "chroma.sqlite3"
    database.write_bytes(b"opened once")

    with patch.object(type(settings), "index_dir", property(lambda self: tmp_path)):
        before = retrieval_files_fingerprint()
        database.write_bytes(b"opened twice")
        assert retrieval_files_fingerprint() == before

        (segment / "data_level0.bin").write_bytes(b"reindexed vectors")
        assert retrieval_files_fingerprint() != before


@pytest.mark.parametrize(
    ("target", "attribute", "value"),
    [
        ("democracia.comparator.build.settings", "comparator_context_k", 8),
        ("democracia.comparator.build.settings", "comparator_retry_context_k", 6),
        ("democracia.comparator.build.settings", "comparator_gate_threshold", 0.05),
        ("democracia.comparator.build.settings", "comparator_topic_drift_threshold", 0.35),
        ("democracia.comparator.build", "COMPARATOR_PROMPT_VERSION", "9.9.9"),
        ("democracia.comparator.build", "STATEMENT_VERBS", ("propõe",)),
        ("democracia.comparator.build", "PAST_ACTION_VERBS", frozenset({"criamos"})),
    ],
)
def test_build_key_covers_comparator_settings_and_prompt_version(
    comparator_env: _SearchSpy, target: str, attribute: str, value: object
) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]))

    client = FakeLLMClient(responses=[_lula_answer()])
    with patch(f"{target}.{attribute}", value):
        _build(client)

    assert client.calls


def test_build_rebuilds_when_theme_keywords_change(comparator_env: _SearchSpy) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]))

    edited = [{**THEMES[0], "keywords": [*THEMES[0]["keywords"], "medicamento"]}, THEMES[1]]
    with patch("democracia.comparator.build.load_themes", return_value=edited):
        client = FakeLLMClient(responses=[_lula_answer()])
        _build(client)

    assert client.calls


def test_build_rejects_unknown_or_excluded_theme(comparator_env: _SearchSpy) -> None:
    with pytest.raises(ValueError):
        build_comparisons(theme_id="others", client=FakeLLMClient())


def test_build_uses_the_comparator_model_by_default(comparator_env: _SearchSpy) -> None:
    fake = FakeLLMClient(responses=[_lula_answer()])
    with patch("democracia.comparator.build.get_llm_client", return_value=fake) as factory:
        build_comparisons(embedder=_ConstantEmbedder(), reranker=_UnusedReranker())  # type: ignore[arg-type]

    factory.assert_called_once_with(component="comparator", model=settings.comparator_model)


def test_load_candidates_keeps_config_order_and_registration_status() -> None:
    from democracia.comparator.build import load_candidates

    candidates = load_candidates()
    assert [c["slug"] for c in candidates[:3]] == ["lula", "flavio-bolsonaro", "zema"]
    assert all("status" in c and "status_note" not in c for c in candidates)
    assert candidates[0]["ballot_name"] == "Lula"


def _full_build(comparator_env: _SearchSpy) -> Path:
    files = _build(FakeLLMClient(responses=[_lula_answer(), NO_BASE, NO_BASE]))
    return files["health"]


def test_restricted_build_merges_into_a_current_full_file(comparator_env: _SearchSpy) -> None:
    path = _full_build(comparator_env)
    zema_before = json.loads(path.read_text(encoding="utf-8"))["candidates"]["zema"]

    files = _build(
        FakeLLMClient(responses=[_lula_answer()]), force=True, cells={"health": ["lula"]}
    )

    data = json.loads(files["health"].read_text(encoding="utf-8"))
    assert files["health"] == path
    assert set(data["candidates"]) == {"lula", "zema"}
    assert data["candidates"]["zema"] == zema_before
    assert "partial" not in data


def test_restricted_build_never_replaces_a_stale_full_file(
    comparator_env: _SearchSpy,
) -> None:
    path = _full_build(comparator_env)
    original = path.read_text(encoding="utf-8")
    chunks_file = settings.index_dir / "chunks.jsonl"
    chunks_file.write_text(
        chunks_file.read_text(encoding="utf-8") + json.dumps({"chunk_id": "new_chunk"}) + "\n",
        encoding="utf-8",
    )

    files = _build(FakeLLMClient(responses=[_lula_answer()]), cells={"health": ["lula"]})

    assert path.read_text(encoding="utf-8") == original
    assert files["health"].name == "health.partial.json"
    assert json.loads(files["health"].read_text(encoding="utf-8"))["partial"] is True


def _make_index_stale() -> None:
    chunks_file = settings.index_dir / "chunks.jsonl"
    chunks_file.write_text(
        chunks_file.read_text(encoding="utf-8") + json.dumps({"chunk_id": "new_chunk"}) + "\n",
        encoding="utf-8",
    )


@pytest.fixture
def three_candidates(comparator_env: _SearchSpy):
    with patch(
        "democracia.comparator.build.load_candidates",
        return_value=[*CANDIDATES, THIRD_CANDIDATE],
    ):
        yield comparator_env


def test_successive_restricted_builds_accumulate_in_the_partial_file(
    three_candidates: _SearchSpy,
) -> None:
    _full_build(three_candidates)
    _make_index_stale()

    _build(FakeLLMClient(responses=[_lula_answer()]), cells={"health": ["lula"]})
    files = _build(FakeLLMClient(responses=[NO_BASE]), cells={"health": ["zema"]})

    assert files["health"].name == "health.partial.json"
    assert set(_cells(files)) == {"lula", "zema"}


def test_restricted_build_skips_cells_already_in_the_partial_file(
    three_candidates: _SearchSpy,
) -> None:
    _full_build(three_candidates)
    _make_index_stale()
    _build(FakeLLMClient(responses=[_lula_answer()]), cells={"health": ["lula"]})
    three_candidates.calls.clear()

    files = _build(FakeLLMClient(responses=[]), cells={"health": ["lula"]})

    assert three_candidates.calls == []
    assert files["health"].name == "health.partial.json"


def test_full_build_removes_the_partial_sibling(three_candidates: _SearchSpy) -> None:
    _full_build(three_candidates)
    _make_index_stale()
    _build(FakeLLMClient(responses=[_lula_answer()]), cells={"health": ["lula"]})

    files = _build(FakeLLMClient(responses=[_lula_answer(), NO_BASE, NO_BASE]))

    assert files["health"].name == "health.json"
    assert not files["health"].with_name("health.partial.json").exists()


def test_comparison_files_are_world_readable(comparator_env: _SearchSpy) -> None:
    path = _full_build(comparator_env)
    assert path.stat().st_mode & 0o777 == 0o644


def test_partial_file_is_not_served_as_a_comparison(
    comparator_env: _SearchSpy,
) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]), cells={"health": ["lula"]})
    assert load_comparison("health") is None


def test_build_key_ignores_the_requested_subset(comparator_env: _SearchSpy) -> None:
    path = _full_build(comparator_env)
    key = json.loads(path.read_text(encoding="utf-8"))["build_key"]
    files = _build(
        FakeLLMClient(responses=[_lula_answer()]), force=True, cells={"health": ["lula"]}
    )
    assert json.loads(files["health"].read_text(encoding="utf-8"))["build_key"] == key


def test_build_rebuilds_when_guardrail_code_changes(comparator_env: _SearchSpy) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]))
    client = FakeLLMClient(responses=[_lula_answer()])
    with patch("democracia.comparator.build.guardrail_code_version", return_value="other"):
        _build(client)
    assert client.calls


@pytest.mark.parametrize(("attribute", "value"), [("seed", 7), ("ollama_num_ctx", 4096)])
def test_build_rebuilds_when_sampling_settings_change(
    comparator_env: _SearchSpy, attribute: str, value: int
) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]))
    client = FakeLLMClient(responses=[_lula_answer()])
    with patch.object(settings, attribute, value):
        _build(client)
    assert client.calls


def test_build_rebuilds_when_candidate_status_changes(comparator_env: _SearchSpy) -> None:
    _build(FakeLLMClient(responses=[_lula_answer()]))
    withdrawn = [{**CANDIDATES[0], "status": "withdrawn"}, CANDIDATES[1]]
    client = FakeLLMClient(responses=[_lula_answer()])
    with patch("democracia.comparator.build.load_candidates", return_value=withdrawn):
        _build(client)
    assert client.calls


def test_build_rebuilds_when_retrieval_files_change(comparator_env: _SearchSpy) -> None:
    bm25 = settings.index_dir / "bm25_lula.pkl"
    bm25.write_bytes(b"v1")
    _build(FakeLLMClient(responses=[_lula_answer()]))
    unchanged = FakeLLMClient()
    _build(unchanged)
    assert unchanged.calls == []

    bm25.write_bytes(b"v2")
    client = FakeLLMClient(responses=[_lula_answer()])
    _build(client)
    assert client.calls


def test_write_leaves_no_temporary_files(comparator_env: _SearchSpy) -> None:
    path = _full_build(comparator_env)
    assert [p.name for p in path.parent.iterdir()] == ["health.json"]


def test_load_comparison_rejects_a_file_from_another_index(comparator_env: _SearchSpy) -> None:
    path = _full_build(comparator_env)
    fingerprint = json.loads(path.read_text(encoding="utf-8"))["index_fingerprint"]

    assert load_comparison("health", expected_fingerprint=fingerprint) is not None
    with pytest.raises(StaleComparisonError, match="rebuild the comparisons"):
        load_comparison("health", expected_fingerprint="0123456789ab")


def test_statement_citing_an_off_theme_excerpt_is_dropped(comparator_env: _SearchSpy) -> None:
    POOLS["lula"] = [
        _retrieved(
            "chunk_lula_fiscal",
            "Manteremos o arcabouço fiscal e a meta de resultado primário.",
            "lula",
            0.8,
        )
    ]
    answer = _answer(
        "Lula propõe manter o arcabouço fiscal e a meta de resultado primário.",
        "chunk_lula_fiscal",
        "Manteremos o arcabouço fiscal e a meta de resultado primário",
    )
    lula = _cells(_build(FakeLLMClient(responses=[answer, answer]), cells={"health": ["lula"]}))[
        "lula"
    ]

    assert lula["covered"] is False
    assert lula["statements"] == []
    assert lula["uncovered_reason"] == "off_theme_excerpt"
    assert lula["off_theme_dropped"] >= 1


def test_drop_off_theme_keeps_statements_whose_section_names_the_theme() -> None:
    chunk = _retrieved("c1", "Ampliaremos os leitos de retaguarda.", "lula", 0.5)
    chunk.chunk.section_path = "Saúde > Atenção hospitalar"
    statement = Statement(
        text="Lula propõe ampliar os leitos de retaguarda.",
        citations=[Citation(chunk_id="c1", literal_excerpt="Ampliaremos os leitos de retaguarda")],
    )
    kept, dropped = drop_off_theme([statement], [chunk], theme_terms(THEMES[0]))
    assert (len(kept), dropped) == (1, 0)
