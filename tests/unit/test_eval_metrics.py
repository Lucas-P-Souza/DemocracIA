import pytest

from democracia.evaluation.golden_set import GoldenItem
from democracia.evaluation.metrics import (
    comparator_path_metrics,
    coverage_summary,
    covered_candidates,
    cross_candidate_metrics,
    is_retrieval_hit,
    mean_by_group,
    ndcg,
    rank_metrics,
)
from democracia.schemas import Answer, Chunk, Citation, RetrievedChunk, Statement

EXCERPT = "Ampliaremos o programa de estímulos para uso de câmeras corporais pelas polícias"


def make_chunk(
    chunk_id: str, start: int, end: int, text: str = "Texto sobre saneamento básico.", **kw
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        candidate=kw.get("candidate", "cand-a"),
        party="PA",
        start_page=start,
        end_page=end,
        section_path="Segurança pública",
        chunk_type="text",
        text=text,
        token_count=40,
    )


@pytest.fixture
def answerable() -> GoldenItem:
    return GoldenItem(
        id="ans-001",
        question="O que o plano propõe sobre câmeras corporais?",
        candidate="cand-a",
        type="answerable",
        theme="public_security",
        expected_pages=(30, 30),
        key_excerpt=EXCERPT,
    )


def test_page_overlap_is_not_a_hit_without_the_excerpt(answerable) -> None:
    overlapping = make_chunk("c1", 29, 30)
    assert not is_retrieval_hit(answerable, overlapping)
    assert is_retrieval_hit(answerable, overlapping, page_overlap=True)
    assert not is_retrieval_hit(answerable, make_chunk("c2", 31, 32), page_overlap=True)


def test_is_retrieval_hit_accepts_excerpt_outside_expected_pages(answerable) -> None:
    chunk = make_chunk("c3", 12, 12, text=f"**Segurança** {EXCERPT} em todo o país.")

    assert is_retrieval_hit(answerable, chunk)


def test_rank_metrics_scores_text_hits_and_reports_page_overlap_apart(answerable) -> None:
    ranked = [
        make_chunk("c1", 5, 5),
        make_chunk("c2", 30, 31),
        make_chunk("c3", 12, 12, text=f"{EXCERPT} em todo o país."),
    ]

    metrics = rank_metrics(answerable, ranked)

    assert metrics["recall@3"] == 1.0
    assert metrics["mrr"] == pytest.approx(1 / 3)
    assert metrics["ndcg@10"] == pytest.approx(0.5)
    assert metrics["page_mrr"] == 0.5
    assert metrics["page_recall@3"] == 1.0


def test_rank_metrics_without_text_match_ignores_page_overlap_in_primary_scores(
    answerable,
) -> None:
    metrics = rank_metrics(answerable, [make_chunk("c1", 30, 30)])

    assert metrics["recall@10"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["page_recall@3"] == 1.0


def test_ndcg_discounts_late_and_rewards_multiple_hits() -> None:
    assert ndcg([1]) == 1.0
    assert ndcg([]) == 0.0
    assert ndcg([11]) == 0.0
    assert ndcg([2, 4]) < ndcg([1, 2]) == 1.0


def test_cross_candidate_metrics_need_the_right_candidate(answerable) -> None:
    ranked = [
        make_chunk("f1", 30, 30, text=EXCERPT, candidate="cand-b"),
        make_chunk("c1", 30, 30, text=EXCERPT, candidate="cand-a"),
    ]

    metrics = cross_candidate_metrics(answerable, ranked)

    assert metrics["cross_mrr"] == 0.5
    assert metrics["cross_recall@3"] == 1.0
    assert metrics["own_candidate_top1"] == 0.0
    assert metrics["foreign_top5"] == 0.5


def test_cross_candidate_metrics_miss_when_only_another_candidate_has_the_text(
    answerable,
) -> None:
    ranked = [make_chunk("f1", 30, 30, text=EXCERPT, candidate="cand-b")]

    assert cross_candidate_metrics(answerable, ranked)["cross_recall@10"] == 0.0


def test_comparator_path_metrics_locate_the_golden_chunk_in_the_pool(answerable) -> None:
    pool = [make_chunk(f"c{i}", i, i) for i in range(6)]
    pool[5] = make_chunk("hit", 9, 9, text=EXCERPT)

    metrics = comparator_path_metrics(answerable, pool, context_k=4, retry_k=4)

    assert metrics["in_first_context"] == 0.0
    assert metrics["in_both_contexts"] == 1.0
    assert metrics["in_pool"] == 1.0
    assert metrics["pool_mrr"] == pytest.approx(1 / 6)


def test_rank_metrics_ignores_traps() -> None:
    trap = GoldenItem(
        id="na-001",
        question="Qual é a posição do plano sobre o voto distrital?",
        candidate="cand-a",
        type="not_addressed",
        theme="political_institutional_reform",
        note="Tema ausente do plano.",
        keywords=["voto distrital"],
        addressed_by=["cand-b"],
    )

    assert rank_metrics(trap, [make_chunk("c1", 1, 1)])["mrr"] == 0.0


def test_mean_by_group_averages_per_key() -> None:
    rows = [
        {"candidate": "b", "mrr": 1.0},
        {"candidate": "a", "mrr": 0.5},
        {"candidate": "a", "mrr": 0.0},
    ]

    assert mean_by_group(rows, "candidate", ("mrr",)) == [
        {"candidate": "a", "count": 2, "mrr": 0.25},
        {"candidate": "b", "count": 1, "mrr": 1.0},
    ]


def test_covered_candidates_counts_only_cited_sources() -> None:
    sources = [
        RetrievedChunk(chunk=make_chunk("a1", 3, 3, candidate="cand-a")),
        RetrievedChunk(chunk=make_chunk("b1", 7, 7, candidate="cand-b")),
        RetrievedChunk(chunk=make_chunk("c1", 2, 2, candidate="cand-c")),
    ]
    statements = [
        Statement(
            candidate="cand-b",
            text="Prevê ampliar a rede de saneamento.",
            citations=[Citation(chunk_id="b1", literal_excerpt="saneamento básico")],
        ),
        Statement(
            candidate="cand-a",
            text="Propõe universalizar o esgoto tratado.",
            citations=[Citation(chunk_id="a1", literal_excerpt="saneamento básico")],
        ),
    ]
    answer = Answer(
        question="O que os candidatos propõem para o saneamento?",
        abstain=False,
        verified_statements=statements,
        sources=sources,
    )

    assert covered_candidates(answer) == ["cand-a", "cand-b"]


def test_coverage_summary_reports_missing_and_unexpected() -> None:
    summary = coverage_summary(["cand-a", "cand-d"], ["cand-a", "cand-b", "cand-c"])

    assert summary["missing"] == ["cand-b", "cand-c"]
    assert summary["unexpected"] == ["cand-d"]
    assert summary["coverage"] == pytest.approx(1 / 3)
