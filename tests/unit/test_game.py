from __future__ import annotations

import json
from unittest.mock import patch

from democracia.game.build_questions import build_game_questions, load_game_questions
from democracia.game.engine import GameQuestion, GameState, select_game_questions
from democracia.game.masking import has_identity_leak, mask_entities
from democracia.schemas import Chunk


def test_mask_entities_replaces_all_identifiers() -> None:
    candidates = [
        {
            "slug": "lula",
            "name": "Luiz Inácio Lula da Silva",
            "ballot_name": "Lula",
            "party": "Partido dos Trabalhadores",
            "party_acronym": "PT",
            "number": 13,
            "aliases": ["Presidente Lula", "Lula"],
        },
        {
            "slug": "zema",
            "name": "Romeu Zema Neto",
            "ballot_name": "Romeu Zema",
            "party": "Novo",
            "party_acronym": "NOVO",
            "number": 30,
            "aliases": ["Zema", "Governador Zema"],
        },
    ]

    sample_text = (
        "No plano de governo do Presidente Lula e do PT, com o número 13, "
        "propõe-se ampliar o SUS. Já Romeu Zema pelo NOVO propõe privatizações."
    )

    masked = mask_entities(sample_text, candidates)

    assert "Presidente Lula" not in masked
    assert "Romeu Zema" not in masked
    assert "PT" not in masked
    assert "NOVO" not in masked
    assert "13" not in masked
    assert "[CANDIDATO]" in masked
    assert "[PARTIDO]" in masked
    assert "[NÚMERO]" in masked


def test_has_identity_leak_detects_prohibited_markers() -> None:
    leak_samples = [
        "No meu governo, reduzimos a pobreza extrema em 30%.",
        "Quando fui presidente da República, criamos novas universidades.",
        "Apoiamos as diretrizes do governo de Minas Gerais.",
        "Nosso partido sempre defendeu a reforma agrária.",
        "Expandiremos o programa Bolsa Família para jovens.",
    ]

    for sample in leak_samples:
        assert has_identity_leak(sample) is True

    valid_proposal = (
        "Instituir linha de crédito especial para cooperativas agrícolas "
        "e modernizar a infraestrutura de irrigação no semiárido."
    )
    assert has_identity_leak(valid_proposal) is False


def test_game_state_scoring_and_theme_breakdown() -> None:
    state = GameState(total_rounds=2)

    q1 = GameQuestion(
        id="q1",
        masked_text="Proposta de saúde...",
        original_text="Proposta de saúde original...",
        correct_candidate="lula",
        theme="health",
        approved=True,
    )
    q2 = GameQuestion(
        id="q2",
        masked_text="Proposta de economia...",
        original_text="Proposta de economia original...",
        correct_candidate="zema",
        theme="economy_employment",
        approved=True,
    )

    rec1 = state.record_guess(q1, "lula")
    assert rec1.is_correct is True
    assert state.score == 1
    assert state.current_round == 1
    assert state.is_finished is False

    rec2 = state.record_guess(q2, "flavio-bolsonaro")
    assert rec2.is_correct is False
    assert state.score == 1
    assert state.current_round == 2
    assert state.is_finished is True

    breakdown = state.get_theme_breakdown()
    assert breakdown["health"]["correct"] == 1
    assert breakdown["health"]["total"] == 1
    assert breakdown["economy_employment"]["correct"] == 0
    assert breakdown["economy_employment"]["total"] == 1


def test_select_game_questions_balancing_and_determinism() -> None:
    questions = [
        GameQuestion(
            id=f"q_{cand}_{idx}",
            masked_text=f"Proposta {cand} {idx}",
            original_text=f"Original {cand} {idx}",
            correct_candidate=cand,
            theme="health",
            approved=True,
        )
        for cand in ["lula", "flavio-bolsonaro", "zema"]
        for idx in range(10)
    ]

    selected_1 = select_game_questions(questions, num_questions=6, seed=42)
    selected_2 = select_game_questions(questions, num_questions=6, seed=42)

    assert len(selected_1) == 6
    assert [q.id for q in selected_1] == [q.id for q in selected_2]

    candidates_chosen = [q.correct_candidate for q in selected_1]
    assert candidates_chosen.count("lula") == 2
    assert candidates_chosen.count("flavio-bolsonaro") == 2
    assert candidates_chosen.count("zema") == 2


def test_build_and_load_game_questions_pipeline(tmp_path) -> None:
    mock_chunks = [
        Chunk(
            chunk_id="chunk_01",
            candidate="lula",
            party="PT",
            start_page=5,
            end_page=5,
            section_path="Saúde > Atenção Básica",
            chunk_type="text",
            text="Construir novas Unidades Básicas de Saúde integradas na região norte.",
            token_count=50,
            theme="health",
        ),
        Chunk(
            chunk_id="chunk_02",
            candidate="zema",
            party="NOVO",
            start_page=12,
            end_page=12,
            section_path="Economia > Desregulamentação",
            chunk_type="text",
            text="Reduzir impostos e desregulamentar o setor produtivo estadual.",
            token_count=45,
            theme="economy_employment",
        ),
    ]

    candidate_configs = [
        {"slug": "lula", "name": "Lula", "party_acronym": "PT", "aliases": ["Lula"]},
        {"slug": "zema", "name": "Romeu Zema", "party_acronym": "NOVO", "aliases": ["Zema"]},
    ]
    theme_configs = [
        {"id": "health", "name": "Saúde", "keywords": ["saúde", "unidades básicas"]},
        {"id": "economy_employment", "name": "Economia", "keywords": ["economia", "impostos"]},
    ]

    out_file = tmp_path / "game_questions.json"

    with (
        patch(
            "democracia.game.build_questions.load_indexed_chunks",
            return_value=mock_chunks,
        ),
        patch(
            "democracia.game.build_questions.load_candidate_configs",
            return_value=candidate_configs,
        ),
        patch(
            "democracia.game.build_questions.load_theme_configs",
            return_value=theme_configs,
        ),
    ):
        questions = build_game_questions(output_path=out_file, target_per_candidate=2)
        assert len(questions) == 2
        assert out_file.exists()

        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert len(data) == 2

        loaded = load_game_questions(out_file)
        assert len(loaded) == 2
        assert loaded[0].approved is True
