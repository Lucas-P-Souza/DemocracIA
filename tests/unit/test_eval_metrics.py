import pytest

from democracia.evaluation.golden_set import GoldenItem
from democracia.evaluation.metrics import (
    coverage_summary,
    covered_candidates,
    is_retrieval_hit,
    mean_by_group,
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


def test_is_retrieval_hit_accepts_chunk_overlapping_expected_pages(answerable) -> None:
    assert is_retrieval_hit(answerable, make_chunk("c1", 29, 30))
    assert not is_retrieval_hit(answerable, make_chunk("c2", 31, 32))


def test_is_retrieval_hit_accepts_excerpt_outside_expected_pages(answerable) -> None:
    chunk = make_chunk("c3", 12, 12, text=f"**Segurança** {EXCERPT} em todo o país.")

    assert is_retrieval_hit(answerable, chunk)


def test_rank_metrics_scores_first_hit(answerable) -> None:
    ranked = [make_chunk("c1", 5, 5), make_chunk("c2", 30, 31), make_chunk("c3", 30, 30)]

    metrics = rank_metrics(answerable, ranked)

    assert metrics == {"recall@3": 1.0, "recall@5": 1.0, "recall@10": 1.0, "mrr": 0.5}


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
