from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from run_comparator_eval import check_all_statements, check_statement, score

from democracia.schemas import Chunk

CANDIDATE = {
    "slug": "ronaldo-caiado",
    "name": "Ronaldo Ramos Caiado",
    "ballot_name": "Ronaldo Caiado",
    "aliases": ["Caiado"],
}
CHUNKS = {
    "san": Chunk(
        chunk_id="san",
        candidate="ronaldo-caiado",
        party="PSD",
        start_page=48,
        end_page=48,
        section_path="INFRAESTRUTURA",
        chunk_type="list",
        text="Universalização do saneamento básico até 2033. Adotamos o novo marco legal em 2020.",
        token_count=20,
    )
}


def _statement(text: str, excerpt: str) -> dict[str, Any]:
    return {"text": text, "citations": [{"chunk_id": "san", "literal_excerpt": excerpt}]}


def test_check_statement_accepts_a_faithful_statement() -> None:
    statement = _statement(
        "Ronaldo Caiado propõe universalizar o saneamento básico até 2033.",
        "Universalização do saneamento básico até 2033",
    )
    assert check_statement(statement, CANDIDATE, CHUNKS) == []


@pytest.mark.parametrize(
    ("text", "excerpt", "failure"),
    [
        (
            "Ronaldo Caiado determina a universalização do saneamento.",
            "Universalização do saneamento básico até 2033",
            "statement_form",
        ),
        (
            "Ronaldo Caiado propõe universalizar o saneamento básico.",
            "Universalização do saneamento básico até 2030",
            "citation_not_literal",
        ),
        (
            "Ronaldo Caiado propõe universalizar o saneamento até 2030.",
            "Universalização do saneamento básico até 2033",
            "unsupported_number",
        ),
        (
            "Ronaldo Caiado propõe privatizar a coleta de lixo urbano.",
            "Universalização do saneamento básico até 2033",
            "unsupported_statement",
        ),
        (
            "Ronaldo Caiado defende o novo marco legal do saneamento.",
            "Adotamos o novo marco legal em 2020",
            "possible_past_action",
        ),
    ],
)
def test_check_statement_flags_each_failure(text: str, excerpt: str, failure: str) -> None:
    assert failure in check_statement(_statement(text, excerpt), CANDIDATE, CHUNKS)


def test_score_reports_recall_precision_and_per_candidate_counts() -> None:
    rows = [
        {
            "theme": "housing_sanitation",
            "candidate": "ronaldo-caiado",
            "expected": "covered",
            "evidence_chunk_ids": ["san"],
        },
        {
            "theme": "taxes_fiscal",
            "candidate": "ronaldo-caiado",
            "expected": "covered",
            "evidence_chunk_ids": ["fiscal"],
        },
        {
            "theme": "culture_sports",
            "candidate": "ronaldo-caiado",
            "expected": "absent",
            "evidence_chunk_ids": [],
        },
    ]
    covered_cell = {
        "covered": True,
        "status": "covered",
        "attempts": 1,
        "best_rerank_score": 0.9,
        "sources": [{"chunk_id": "san"}],
        "statements": [
            _statement(
                "Ronaldo Caiado propõe universalizar o saneamento básico até 2033.",
                "Universalização do saneamento básico até 2033",
            )
        ],
    }
    missed_cell = {
        "covered": False,
        "status": "model_found_no_basis",
        "attempts": 2,
        "best_rerank_score": 0.2,
        "diagnostics": {"retrieved": [{"chunk_id": "other"}, {"chunk_id": "fiscal"}]},
    }
    absent_cell = {"covered": False, "status": "model_found_no_basis", "best_rerank_score": 0.01}
    cells = {
        ("housing_sanitation", "ronaldo-caiado"): covered_cell,
        ("taxes_fiscal", "ronaldo-caiado"): missed_cell,
        ("culture_sports", "ronaldo-caiado"): absent_cell,
    }

    metrics = score(rows, cells, {"ronaldo-caiado": CANDIDATE}, CHUNKS)

    assert metrics["must_cover_recall"] == 0.5
    assert metrics["must_abstain_precision"] == 1.0
    assert metrics["per_candidate"]["ronaldo-caiado"] == {
        "cover_total": 2,
        "cover_ok": 1,
        "abstain_total": 1,
        "abstain_ok": 1,
    }
    assert metrics["details"][1]["evidence_rank"] == 2
    assert metrics["check_failures"] == {}
    assert metrics["gate_calibration"]["threshold"] < 0.2


def test_score_reports_the_share_of_covered_cells_citing_the_labelled_evidence() -> None:
    rows = [
        {
            "theme": theme,
            "candidate": "ronaldo-caiado",
            "expected": "covered",
            "evidence_chunk_ids": ["san"],
        }
        for theme in ("housing_sanitation", "taxes_fiscal")
    ]
    cells = {
        ("housing_sanitation", "ronaldo-caiado"): {
            "covered": True,
            "status": "covered",
            "sources": [{"chunk_id": "san"}],
            "statements": [],
        },
        ("taxes_fiscal", "ronaldo-caiado"): {
            "covered": True,
            "status": "covered",
            "sources": [{"chunk_id": "fiscal"}],
            "statements": [],
        },
    }

    metrics = score(rows, cells, {"ronaldo-caiado": CANDIDATE}, CHUNKS)

    assert metrics["must_cover_recall"] == 1.0
    assert metrics["must_cover_cites_evidence"] == 0.5


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _cell(*statements: dict[str, Any]) -> dict[str, Any]:
    return {"candidates": {"ronaldo-caiado": {"statements": list(statements)}}}


def test_check_all_statements_reads_only_served_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("run_comparator_eval.index_fingerprint_if_present", lambda: "current")
    good = _statement(
        "Ronaldo Caiado propõe universalizar o saneamento básico até 2033.",
        "Universalização do saneamento básico até 2033",
    )
    unfaithful = _statement("Ronaldo Caiado propõe zerar a dívida pública.", "saneamento básico")
    missing_chunk = {
        "text": "Ronaldo Caiado propõe ampliar a rede.",
        "citations": [{"chunk_id": "gone", "literal_excerpt": "ampliar a rede"}],
    }
    _write(
        tmp_path / "sanitation.json", {"index_fingerprint": "current", **_cell(good, missing_chunk)}
    )
    _write(tmp_path / "health.json", {"index_fingerprint": "old", **_cell(unfaithful)})
    _write(
        tmp_path / "economy.partial.json",
        {"index_fingerprint": "current", "partial": True, **_cell(unfaithful)},
    )

    result = check_all_statements(tmp_path, {CANDIDATE["slug"]: CANDIDATE}, CHUNKS)

    assert result["statements_checked"] == 1
    assert result["statements_skipped"] == 1
    assert result["flagged"] == []
