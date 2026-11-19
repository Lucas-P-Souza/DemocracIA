from unittest.mock import patch

import pytest

from democracia.retrieval.gate import (
    calibrate_gate,
    calibrate_gate_holdout,
    evaluate_gate,
    passes_gate,
)
from democracia.retrieval.hybrid import retrieve
from democracia.retrieval.search import fuse_query_results, multi_query_search
from democracia.schemas import Chunk, RetrievedChunk
from democracia.settings import settings


def _make_chunk_payload(chunk_id: str, candidate: str = "cand_a") -> dict:
    return {
        "id": chunk_id,
        "text": f"Sample proposal text for chunk {chunk_id}",
        "metadata": {
            "candidate": candidate,
            "party": "Party Alpha",
            "start_page": 1,
            "end_page": 2,
            "section_path": "Education / Primary",
            "chunk_type": "text",
            "token_count": 50,
            "theme": "education",
            "theme_score": 0.88,
            "is_proposal": True,
            "proposal_score": 0.92,
        },
    }


@patch("democracia.retrieval.hybrid.get_chunks_by_ids")
@patch("democracia.retrieval.hybrid.query_bm25")
@patch("democracia.retrieval.hybrid.query_dense")
def test_retrieve_rrf_scoring_and_ranking_order(
    mock_query_dense, mock_query_bm25, mock_get_chunks
) -> None:
    candidate = "cand_a"

    mock_query_dense.return_value = [
        {"id": "doc_dense_top", "score": 0.95},
        {"id": "doc_both", "score": 0.85},
        {"id": "doc_dense_only", "score": 0.70},
    ]
    mock_query_bm25.return_value = [
        {"id": "doc_both", "score": 25.0},
        {"id": "doc_bm25_only", "score": 18.0},
        {"id": "doc_dense_top", "score": 10.0},
    ]
    mock_get_chunks.side_effect = lambda ids: [_make_chunk_payload(cid, candidate) for cid in ids]

    results = retrieve(
        query_text="educação e saúde",
        query_embedding=[0.1, 0.2, 0.3],
        candidates=[candidate],
        k=10,
        use_dense=True,
        use_bm25=True,
    )

    assert candidate in results
    candidate_results = results[candidate]

    expected_order = ["doc_both", "doc_dense_top", "doc_bm25_only", "doc_dense_only"]
    retrieved_ids = [r.chunk.chunk_id for r in candidate_results]
    assert retrieved_ids == expected_order

    rrf_k = settings.rrf_k

    assert candidate_results[0].rrf_score == pytest.approx(1.0 / (rrf_k + 2) + 1.0 / (rrf_k + 1))
    assert candidate_results[0].dense_score == 0.85
    assert candidate_results[0].bm25_score == 25.0
    assert candidate_results[0].rerank_score is None

    assert candidate_results[1].rrf_score == pytest.approx(1.0 / (rrf_k + 1) + 1.0 / (rrf_k + 3))
    assert candidate_results[1].dense_score == 0.95
    assert candidate_results[1].bm25_score == 10.0

    assert candidate_results[2].rrf_score == pytest.approx(1.0 / (rrf_k + 2))
    assert candidate_results[2].dense_score is None
    assert candidate_results[2].bm25_score == 18.0

    assert candidate_results[3].rrf_score == pytest.approx(1.0 / (rrf_k + 3))
    assert candidate_results[3].dense_score == 0.70
    assert candidate_results[3].bm25_score is None


@patch("democracia.retrieval.hybrid.get_chunks_by_ids")
@patch("democracia.retrieval.hybrid.query_bm25")
@patch("democracia.retrieval.hybrid.query_dense")
def test_retrieve_dense_only(mock_query_dense, mock_query_bm25, mock_get_chunks) -> None:
    candidate = "cand_a"
    mock_query_dense.return_value = [
        {"id": "doc_1", "score": 0.90},
        {"id": "doc_2", "score": 0.80},
    ]
    mock_get_chunks.side_effect = lambda ids: [_make_chunk_payload(cid, candidate) for cid in ids]

    results = retrieve(
        query_text="teste",
        query_embedding=[0.1],
        candidates=[candidate],
        k=10,
        use_dense=True,
        use_bm25=False,
    )

    mock_query_bm25.assert_not_called()
    assert len(results[candidate]) == 2
    assert results[candidate][0].chunk.chunk_id == "doc_1"
    assert results[candidate][0].bm25_score is None
    assert results[candidate][0].dense_score == 0.90
    assert results[candidate][0].rrf_score == pytest.approx(1.0 / (settings.rrf_k + 1))


@patch("democracia.retrieval.hybrid.get_chunks_by_ids")
@patch("democracia.retrieval.hybrid.query_bm25")
@patch("democracia.retrieval.hybrid.query_dense")
def test_retrieve_bm25_only(mock_query_dense, mock_query_bm25, mock_get_chunks) -> None:
    candidate = "cand_a"
    mock_query_bm25.return_value = [
        {"id": "doc_1", "score": 15.0},
        {"id": "doc_2", "score": 8.0},
    ]
    mock_get_chunks.side_effect = lambda ids: [_make_chunk_payload(cid, candidate) for cid in ids]

    results = retrieve(
        query_text="teste",
        query_embedding=[0.1],
        candidates=[candidate],
        k=10,
        use_dense=False,
        use_bm25=True,
    )

    mock_query_dense.assert_not_called()
    assert len(results[candidate]) == 2
    assert results[candidate][0].chunk.chunk_id == "doc_1"
    assert results[candidate][0].dense_score is None
    assert results[candidate][0].bm25_score == 15.0
    assert results[candidate][0].rrf_score == pytest.approx(1.0 / (settings.rrf_k + 1))


@patch("democracia.retrieval.hybrid.get_chunks_by_ids")
@patch("democracia.retrieval.hybrid.query_bm25")
@patch("democracia.retrieval.hybrid.query_dense")
def test_retrieve_empty_results(mock_query_dense, mock_query_bm25, mock_get_chunks) -> None:
    mock_query_dense.return_value = []
    mock_query_bm25.return_value = []

    results = retrieve(
        query_text="consulta vazia",
        query_embedding=[0.1],
        candidates=["cand_empty"],
        k=10,
    )

    mock_get_chunks.assert_not_called()
    assert results == {"cand_empty": []}


@patch("democracia.retrieval.hybrid.get_chunks_by_ids")
@patch("democracia.retrieval.hybrid.query_bm25")
@patch("democracia.retrieval.hybrid.query_dense")
def test_retrieve_top_k_cutoff(mock_query_dense, mock_query_bm25, mock_get_chunks) -> None:
    candidate = "cand_a"
    mock_query_dense.return_value = [
        {"id": f"doc_{i}", "score": 1.0 - (i * 0.1)} for i in range(1, 6)
    ]
    mock_query_bm25.return_value = []
    mock_get_chunks.side_effect = lambda ids: [_make_chunk_payload(cid, candidate) for cid in ids]

    results = retrieve(
        query_text="teste cutoff",
        query_embedding=[0.1],
        candidates=[candidate],
        k=2,
    )

    assert len(results[candidate]) == 2
    assert results[candidate][0].chunk.chunk_id == "doc_1"
    assert results[candidate][1].chunk.chunk_id == "doc_2"


@patch("democracia.retrieval.hybrid.get_chunks_by_ids")
@patch("democracia.retrieval.hybrid.query_bm25")
@patch("democracia.retrieval.hybrid.query_dense")
def test_retrieve_multiple_candidates(mock_query_dense, mock_query_bm25, mock_get_chunks) -> None:
    candidates = ["cand_1", "cand_2"]

    mock_query_dense.side_effect = lambda emb, candidate, k: [
        {"id": f"{candidate}_doc_dense", "score": 0.9}
    ]
    mock_query_bm25.side_effect = lambda query, candidate, k: [
        {"id": f"{candidate}_doc_bm25", "score": 12.0}
    ]
    mock_get_chunks.side_effect = lambda ids: [
        _make_chunk_payload(cid, candidate=cid.split("_")[0]) for cid in ids
    ]

    results = retrieve(
        query_text="proposta",
        query_embedding=[0.1],
        candidates=candidates,
        k=5,
    )

    assert set(results.keys()) == set(candidates)
    assert len(results["cand_1"]) == 2
    assert len(results["cand_2"]) == 2
    assert {r.chunk.chunk_id for r in results["cand_1"]} == {
        "cand_1_doc_dense",
        "cand_1_doc_bm25",
    }
    assert {r.chunk.chunk_id for r in results["cand_2"]} == {
        "cand_2_doc_dense",
        "cand_2_doc_bm25",
    }


def test_passes_gate_score_above_threshold() -> None:
    assert passes_gate(best_rerank_score=0.85, threshold=0.5) is True


def test_passes_gate_score_exactly_equal_threshold() -> None:
    assert passes_gate(best_rerank_score=0.5, threshold=0.5) is True


def test_passes_gate_score_below_threshold() -> None:
    assert passes_gate(best_rerank_score=0.499, threshold=0.5) is False


def test_passes_gate_none_score() -> None:
    assert passes_gate(best_rerank_score=None, threshold=0.5) is False
    assert passes_gate(best_rerank_score=None, threshold=0.0) is False
    assert passes_gate(best_rerank_score=None, threshold=-1.0) is False


def test_passes_gate_negative_scores() -> None:
    assert passes_gate(best_rerank_score=-0.2, threshold=-0.5) is True
    assert passes_gate(best_rerank_score=-0.5, threshold=-0.5) is True
    assert passes_gate(best_rerank_score=-0.6, threshold=-0.5) is False


def test_passes_gate_zero_threshold() -> None:
    assert passes_gate(best_rerank_score=0.0, threshold=0.0) is True
    assert passes_gate(best_rerank_score=0.001, threshold=0.0) is True
    assert passes_gate(best_rerank_score=-0.001, threshold=0.0) is False


def test_evaluate_gate_rates() -> None:
    point = evaluate_gate([0.9, 0.4, 0.02], [0.3, 0.001], threshold=0.1)
    assert point.answerable_pass_rate == 2 / 3
    assert point.trap_block_rate == 0.5
    assert point.balanced_accuracy == (2 / 3 + 0.5) / 2


def test_calibrate_gate_separable_scores_picks_midpoint() -> None:
    point = calibrate_gate([0.6, 0.8, 0.95], [0.01, 0.2])
    assert point.threshold == (0.2 + 0.6) / 2
    assert point.answerable_pass_rate == 1.0
    assert point.trap_block_rate == 1.0


def test_calibrate_gate_ties_prefer_lowest_threshold() -> None:
    point = calibrate_gate([0.2, 0.8], [0.5, 0.9])
    assert point.threshold == 0.2
    assert point.balanced_accuracy == 0.5


def test_calibrate_gate_rejects_empty_scores() -> None:
    with pytest.raises(ValueError):
        calibrate_gate([], [])


def test_table_of_contents_filter_only_matches_top_level_toc() -> None:
    from democracia.retrieval.search import _is_table_of_contents
    from democracia.schemas import Chunk

    def chunk(path: str) -> Chunk:
        return Chunk(
            chunk_id="c1",
            candidate="ronaldo-caiado",
            party="UNIÃO",
            start_page=75,
            end_page=75,
            section_path=path,
            chunk_type="text",
            text="Fortalecer o SUS e reduzir as filas.",
            token_count=10,
        )

    assert _is_table_of_contents(chunk("**SUMÁRIO**"))
    assert _is_table_of_contents(chunk("Índice > Capítulo 1"))
    assert not _is_table_of_contents(chunk("TEMA 25 SAÚDE > Sumário executivo"))


def test_table_of_contents_filter_matches_thematic_index() -> None:
    from democracia.ingestion.structure import is_toc_title

    assert is_toc_title("**ÍNDICE TEMÁTICO**")
    assert is_toc_title("ÍNDICE Sumário")
    assert not is_toc_title("Sumário executivo")


def test_table_of_contents_filter_detects_page_entries_by_content() -> None:
    from democracia.retrieval.search import _is_table_of_contents
    from democracia.schemas import Chunk

    def chunk(text: str) -> Chunk:
        return Chunk(
            chunk_id="c2",
            candidate="flavio-bolsonaro",
            party="PL",
            start_page=5,
            end_page=5,
            section_path="**SAÚDE**",
            chunk_type="text",
            text=text,
            token_count=10,
        )

    assert _is_table_of_contents(chunk("INSS sem fila ........ 26\nMais médicos ........ 31"))
    assert _is_table_of_contents(chunk("|SEGURANÇA PÚBLICA|05|\n|EDUCAÇÃO|12|"))
    assert not _is_table_of_contents(chunk("Zerar a fila do INSS em 12 meses.\nAmpliar o SUS."))


def test_table_of_contents_filter_detects_entries_inside_table_rows() -> None:
    from democracia.retrieval.search import _is_table_of_contents
    from democracia.schemas import Chunk

    text = (
        "|Armazenamento de safras .......................... 31, 53|\n|---|\n"
        "|INSS gestão profissional ........................ 26|"
    )
    chunk = Chunk(
        chunk_id="c3",
        candidate="flavio-bolsonaro",
        party="PL",
        start_page=5,
        end_page=5,
        section_path="**AGRO**",
        chunk_type="table",
        text=text,
        token_count=10,
    )

    assert _is_table_of_contents(chunk)


def _hit(
    chunk_id: str, rrf: float, text: str = "Ampliar a rede de UBS no interior."
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate="cand_a",
        party="Party Alpha",
        start_page=3,
        end_page=3,
        section_path="Saúde",
        chunk_type="text",
        text=text,
        token_count=12,
    )
    return RetrievedChunk(chunk=chunk, rrf_score=rrf, bm25_score=rrf * 100)


def test_fuse_query_results_sums_rrf_over_queries() -> None:
    by_name = [_hit("ubs", 0.016), _hit("hospital", 0.015)]
    by_keywords = [_hit("vacina", 0.0163), _hit("ubs", 0.0161)]

    fused = fuse_query_results([by_name, by_keywords])

    assert [item.chunk.chunk_id for item in fused] == ["ubs", "vacina", "hospital"]
    assert fused[0].rrf_score == pytest.approx(0.0321)
    assert fused[0].bm25_score == pytest.approx(1.61)
    assert by_name[0].rrf_score == 0.016


class _RecordingReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self, query: str, items: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        self.calls.append((query, [item.chunk.chunk_id for item in items], top_k))
        for position, item in enumerate(items):
            item.rerank_score = 1.0 - position / 10
        return items[:top_k]


def test_multi_query_search_reranks_the_whole_union_without_tables_of_contents() -> None:
    toc = _hit("sumario", 0.02, "Saúde ........ 12\nEducação ........ 18")
    results = {
        "Saúde": {"cand_a": [_hit("ubs", 0.016), toc]},
        "sus hospital vacina": {"cand_a": [_hit("vacina", 0.016), _hit("ubs", 0.015)]},
    }
    reranker = _RecordingReranker()

    with patch(
        "democracia.retrieval.search.retrieve",
        side_effect=lambda query_text, **_: results[query_text],
    ) as mock_retrieve:
        pool = multi_query_search(
            ["Saúde", "sus hospital vacina"],
            [[0.1, 0.2], [0.3, 0.4]],
            rerank_query="Quais são as propostas de Lula para Saúde?",
            candidate="cand_a",
            reranker=reranker,  # type: ignore[arg-type]
        )

    assert mock_retrieve.call_args_list[1].kwargs["query_embedding"] == [0.3, 0.4]
    assert reranker.calls == [("Quais são as propostas de Lula para Saúde?", ["ubs", "vacina"], 2)]
    assert [item.chunk.chunk_id for item in pool] == ["ubs", "vacina"]


def test_multi_query_search_requires_one_embedding_per_query() -> None:
    reranker = _RecordingReranker()
    with pytest.raises(ValueError):
        multi_query_search(["Saúde", "sus"], [[0.1]], "pergunta", "cand_a", reranker)  # type: ignore[arg-type]


def test_holdout_calibration_separable_scores_generalize() -> None:
    folds = calibrate_gate_holdout([0.9, 0.8, 0.7, 0.6], [0.3, 0.2, 0.1, 0.05])

    assert [f.held_out.balanced_accuracy for f in folds] == [1.0, 1.0]


def test_holdout_calibration_exposes_overfitting_on_overlapping_scores() -> None:
    answerable = [0.9, 0.8, 0.12, 0.11, 0.7, 0.1]
    traps = [0.15, 0.14, 0.13, 0.05, 0.04, 0.6]

    folds = calibrate_gate_holdout(answerable, traps, seed=3)

    assert any(f.held_out.balanced_accuracy < f.calibration.balanced_accuracy for f in folds)


def test_holdout_calibration_is_deterministic_and_needs_two_scores_per_class() -> None:
    answerable, traps = [0.9, 0.7, 0.5, 0.3], [0.4, 0.2, 0.1, 0.05]
    assert calibrate_gate_holdout(answerable, traps) == calibrate_gate_holdout(answerable, traps)
    with pytest.raises(ValueError):
        calibrate_gate_holdout([0.9], traps)
