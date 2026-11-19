import json
from pathlib import Path

import pandas as pd
import pytest
import run_generation_eval
import run_retrieval_eval

from democracia.evaluation.golden_set import GoldenItem
from democracia.schemas import Chunk, RetrievedChunk


def _detail(candidate: str, qtype: str, abstain: bool, statements: int = 0, **discards) -> dict:
    return {
        "id": f"{qtype}-{candidate}",
        "type": qtype,
        "candidate": candidate,
        "abstain": abstain,
        "statements": ["Amplia a vacinação nas escolas."] * statements,
        "discard_reasons": discards,
    }


@pytest.fixture
def details() -> list[dict]:
    return [
        _detail("lula", "answerable", False, statements=2, unverified_citation=1),
        _detail("lula", "answerable", True),
        _detail("lula", "not_addressed", True),
        _detail("zema", "answerable", False, statements=1),
        _detail("zema", "not_addressed", False),
    ]


@pytest.fixture
def comparative_details() -> list[dict]:
    return [
        {
            "id": "cmp-001",
            "theme": "health",
            "abstain": False,
            "covered": ["lula", "zema"],
            "expected": ["lula", "ronaldo-caiado", "zema"],
            "missing": ["ronaldo-caiado"],
            "unexpected": [],
            "coverage": 2 / 3,
        },
        {
            "id": "cmp-002",
            "theme": "education",
            "abstain": True,
            "covered": [],
            "expected": ["lula", "zema"],
            "missing": ["lula", "zema"],
            "unexpected": [],
            "coverage": 0.0,
        },
    ]


def test_load_eval_questions_splits_comparative(tmp_path: Path) -> None:
    rows = [
        {
            "id": "ans-001",
            "question": "Qual é a meta para a alfabetização das crianças?",
            "candidate": "lula",
            "type": "answerable",
            "theme": "education",
            "expected_pages": [31, 31],
            "key_excerpt": "para chegarmos à meta de 80% das nossas crianças alfabetizadas",
            "source": "pdf",
        },
        {
            "id": "cmp-001",
            "question": "Qual é a posição dos candidatos sobre o Mercosul?",
            "candidate": None,
            "type": "comparative",
            "theme": "foreign_policy_defense",
            "expected_pages": None,
            "key_excerpt": None,
            "source": "pdf",
            "note": "Planos com conteúdo relevante: Lula e Romeu Zema.",
            "keywords": ["Mercosul"],
            "addressed_by": ["lula", "zema"],
        },
    ]
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    single, comparative = run_generation_eval.load_eval_questions(path)

    assert [q.id for q in single] == ["ans-001"]
    assert [q.id for q in comparative] == ["cmp-001"]


def test_summarize_single_computes_guardrail_rates(details) -> None:
    summary = run_generation_eval.summarize_single(details)

    assert summary["answerable_total"] == 3
    assert summary["trap_total"] == 2
    assert summary["generated_statements"] == 4
    assert summary["valid_citation_rate"] == pytest.approx(0.75)
    assert summary["correct_abstention_rate"] == pytest.approx(0.5)
    assert summary["false_abstention_rate"] == pytest.approx(1 / 3)


def test_per_candidate_rows_group_by_candidate(details) -> None:
    rows = run_generation_eval.per_candidate_rows(details)

    assert rows[0] == {
        "candidate": "lula",
        "answerable": 2,
        "false_abstentions": 1,
        "kept_statements": 2,
        "unverified_citations": 1,
        "traps": 1,
        "correct_abstentions": 1,
    }
    assert rows[1]["candidate"] == "zema"
    assert rows[1]["correct_abstentions"] == 0


def test_summarize_comparative_reports_abstention_and_coverage(comparative_details) -> None:
    summary = run_generation_eval.summarize_comparative(comparative_details)

    assert summary["comparative_total"] == 2
    assert summary["comparative_abstention_rate"] == pytest.approx(0.5)
    assert summary["mean_coverage"] == pytest.approx(1 / 3)
    assert summary["mean_coverage_when_answered"] == pytest.approx(2 / 3)


def test_render_report_includes_breakdowns(monkeypatch, details, comparative_details) -> None:
    monkeypatch.setattr(run_generation_eval, "format_run_metadata", lambda entries: "- meta\n")
    metrics = {
        **run_generation_eval.summarize_single(details),
        **run_generation_eval.summarize_comparative(comparative_details),
        "discard_reasons": {"unverified_citation": 1},
        "llm_calls": 7,
        "invalid_json_responses": 0,
        "median_latency_seconds": 1.2,
        "p90_latency_seconds": 2.5,
        "candidate_rows": run_generation_eval.per_candidate_rows(details),
        "details": details,
        "comparative_details": comparative_details,
    }

    report = run_generation_eval.render_report(metrics, "qwen2.5:3b-instruct", "golden.jsonl")

    assert "## Per-Candidate Breakdown" in report
    assert "| lula | 2 | 50.0% | 2 | 1 | 1 | 100.0% |" in report
    assert "| cmp-001 | health | no | 2 / 3 | ronaldo-caiado | - |" in report
    assert "- Abstention rate: 50.0%" in report


def _retrieved(
    chunk_id: str,
    page: int,
    rerank: float | None,
    text: str = "Vamos manter o Farmácia Popular com medicamentos gratuitos.",
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate="lula",
        party="PT",
        start_page=page,
        end_page=page,
        section_path="Saúde",
        chunk_type="text",
        text=text,
        token_count=30,
    )
    return RetrievedChunk(chunk=chunk, rerank_score=rerank)


def test_evaluate_query_reports_rank_and_best_rerank_score() -> None:
    item = GoldenItem(
        id="ans-003",
        question="O que muda no programa Farmácia Popular?",
        candidate="lula",
        type="answerable",
        theme="health",
        expected_pages=(36, 36),
        key_excerpt="Uma inovação do programa será incluir exames laboratoriais, de diagnóstico",
    )

    metrics = run_retrieval_eval.evaluate_query(
        item,
        [
            _retrieved("c1", 12, 0.4),
            _retrieved(
                "c2",
                36,
                0.7,
                "Uma inovação do programa será incluir exames laboratoriais, de diagnóstico.",
            ),
        ],
    )

    assert metrics["mrr"] == 0.5
    assert metrics["recall@3"] == 1.0
    assert metrics["best_rerank_score"] == 0.7
    assert metrics["page_mrr"] == 0.5


def test_build_candidate_section_uses_reranker_scores_for_traps() -> None:
    rows = [
        {
            "Tokens": 500,
            "Mode": "bm25",
            "candidate": "lula",
            "type": "answerable",
            "recall@3": 1.0,
            "recall@5": 1.0,
            "recall@10": 1.0,
            "mrr": 1.0,
            "best_rerank_score": 0.0,
        },
        {
            "Tokens": 500,
            "Mode": "bm25",
            "candidate": "lula",
            "type": "not_addressed",
            "recall@3": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "best_rerank_score": 0.0,
        },
        {
            "Tokens": 500,
            "Mode": "hybrid+rerank",
            "candidate": "lula",
            "type": "not_addressed",
            "recall@3": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "best_rerank_score": 0.04,
        },
        {
            "Tokens": 350,
            "Mode": "bm25",
            "candidate": "zema",
            "type": "answerable",
            "recall@3": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "best_rerank_score": 0.0,
        },
    ]

    section = run_retrieval_eval.build_candidate_section(rows, 500, "bm25")

    assert "lula" in section
    assert "zema" not in section
    assert "0.040" in section


def test_build_gate_section_separates_answerable_and_traps() -> None:
    gate_rows = [
        {"id": "ans-001", "candidate": "lula", "type": "answerable", "best_rerank_score": 0.6},
        {"id": "ans-002", "candidate": "zema", "type": "answerable", "best_rerank_score": 0.3},
        {"id": "na-001", "candidate": "lula", "type": "not_addressed", "best_rerank_score": 0.01},
    ]

    section = run_retrieval_eval.build_gate_section(gate_rows)

    assert section.startswith("Answerable queries: 2 | Trap queries: 1")


def _config_row(tokens: int, mode: str, recall5: float, mrr: float, ndcg: float) -> dict:
    return {"Tokens": tokens, "Mode": mode, "Recall@5": recall5, "MRR": mrr, "nDCG@10": ndcg}


def test_select_best_configuration_breaks_saturated_recall_with_ranking_quality() -> None:
    df = pd.DataFrame(
        [
            _config_row(500, "bm25", 1.0, 0.61, 0.70),
            _config_row(500, "hybrid+rerank", 1.0, 0.80, 0.82),
            _config_row(350, "hybrid+rerank", 1.0, 0.80, 0.86),
        ]
    )

    best = run_retrieval_eval.select_best_configuration(df)

    assert (best["Tokens"], best["Mode"]) == (350, "hybrid+rerank")


def test_select_best_configuration_prefers_higher_recall_first() -> None:
    df = pd.DataFrame(
        [_config_row(500, "dense", 0.9, 0.9, 0.9), _config_row(500, "bm25", 0.95, 0.5, 0.5)]
    )
    assert run_retrieval_eval.select_best_configuration(df)["Mode"] == "bm25"


def test_gate_section_reports_a_held_out_check() -> None:
    gate_rows = [
        {"id": f"ans-{i}", "candidate": "lula", "type": "answerable", "best_rerank_score": s}
        for i, s in enumerate([0.9, 0.7, 0.5, 0.3])
    ] + [
        {"id": f"na-{i}", "candidate": "lula", "type": "not_addressed", "best_rerank_score": s}
        for i, s in enumerate([0.05, 0.02, 0.01, 0.2])
    ]

    section = run_retrieval_eval.build_gate_section(gate_rows)

    assert "Held-out check" in section
    assert "held-out half" in section


def test_gate_section_skips_the_held_out_check_for_tiny_classes() -> None:
    gate_rows = [
        {"id": "ans-1", "candidate": "lula", "type": "answerable", "best_rerank_score": 0.6},
        {"id": "na-1", "candidate": "lula", "type": "not_addressed", "best_rerank_score": 0.01},
    ]
    assert "Skipped" in run_retrieval_eval.build_gate_section(gate_rows)


def test_comparator_path_section_summarizes_per_candidate() -> None:
    rows = [
        {
            "id": "ans-1",
            "candidate": "lula",
            "theme": "health",
            "in_first_context": 1.0,
            "in_both_contexts": 1.0,
            "in_pool": 1.0,
            "pool_mrr": 1.0,
        },
        {
            "id": "ans-2",
            "candidate": "lula",
            "theme": "education",
            "in_first_context": 0.0,
            "in_both_contexts": 1.0,
            "in_pool": 1.0,
            "pool_mrr": 0.2,
        },
    ]

    section = run_retrieval_eval.build_comparator_path_section(rows)

    assert "Items: 2" in section
    assert "in_first_context 0.500" in section
    assert "lula" in section
