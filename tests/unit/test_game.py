from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

from democracia.game.build_questions import (
    assemble_game_questions,
    build_game_questions,
    load_game_denylist,
    load_game_questions,
    load_reviewed_rejections,
    load_theme_configs,
    resolve_theme,
)
from democracia.game.engine import GameQuestion, GameState, select_game_questions
from democracia.game.excerpts import (
    Block,
    evaluate_block,
    extract_excerpt,
    is_non_proposal_section,
    proposal_score,
    split_blocks,
)
from democracia.game.masking import (
    EntityMasker,
    GameDenylist,
    contains_mask_token,
    find_identity_leak,
    mask_entities,
)
from democracia.schemas import Chunk
from democracia.settings import PROJECT_ROOT

CANDIDATES = [
    {
        "slug": "lula",
        "name": "Luiz Inácio Lula da Silva",
        "ballot_name": "Lula",
        "party": "Partido dos Trabalhadores",
        "party_acronym": "PT",
        "number": 13,
        "aliases": ["Lula", "Presidente Lula"],
    },
    {
        "slug": "flavio-bolsonaro",
        "name": "Flávio Nantes Bolsonaro",
        "ballot_name": "Flávio Bolsonaro",
        "party": "Partido Liberal",
        "party_acronym": "PL",
        "number": 22,
        "aliases": ["Flávio", "Bolsonaro"],
    },
    {
        "slug": "zema",
        "name": "Romeu Zema Neto",
        "ballot_name": "Romeu Zema",
        "party": "Novo",
        "party_acronym": "NOVO",
        "number": 30,
        "aliases": ["Zema"],
    },
    {
        "slug": "renan-santos",
        "name": "Renan Antônio Ferreira dos Santos",
        "ballot_name": "Renan Santos",
        "party": "Partido Missão",
        "party_acronym": "MISSÃO",
        "number": 99,
        "aliases": ["Renan Santos", "Missão"],
    },
    {
        "slug": "pablo-marcal",
        "name": "Pablo Henrique Costa Marçal",
        "ballot_name": "Pablo Marçal",
        "party": "Partido Renovador Trabalhista Brasileiro",
        "party_acronym": "PRTB",
        "number": 28,
        "aliases": ["Marçal"],
    },
    {
        "slug": "leonardo-avalanche",
        "name": "Leonardo Alves Araújo",
        "ballot_name": "Leonardo Avalanche",
        "party": "Partido Renovador Trabalhista Brasileiro",
        "party_acronym": "PRTB",
        "number": 28,
        "aliases": ["Avalanche"],
    },
]

THEMES = [
    {"id": "health", "keywords": ["sus", "hospital", "saúde", "vacina"]},
    {"id": "education", "keywords": ["escola", "professor", "ensino", "creche"]},
    {"id": "culture_sports", "keywords": ["cultura", "esporte"]},
    {"id": "agriculture_agrarian", "keywords": ["agricultura", "produtor rural"]},
    {"id": "taxes_fiscal", "keywords": ["imposto", "fiscal", "orçamento"]},
    {"id": "infrastructure_transport", "keywords": ["rodovia", "ferrovia", "porto"]},
    {"id": "others", "keywords": ["geral", "introdução"]},
]

DENYLIST = GameDenylist(
    global_terms=("nosso governo", "governo anterior", "atual mandato"),
    candidate_terms={"lula": ("Pé-de-Meia", "Novo PAC"), "zema": ("Minas Gerais",)},
    mask_exempt_terms=("Novo", "Missão"),
    template_labels=("Indicadores sugeridos", "Por que funciona", "Meta"),
)

MASKER = EntityMasker(CANDIDATES, DENYLIST.mask_exempt_terms)

HEALTH_PROPOSAL = (
    "Ampliar a rede de Unidades Básicas de Saúde com horário estendido nas periferias e "
    "contratar equipes completas de saúde da família para reduzir a fila de consultas."
)
EDUCATION_PROPOSAL = (
    "Vamos garantir vaga em creche para todas as crianças de zero a três anos, com "
    "prioridade para famílias inscritas no cadastro único e repasse federal por matrícula."
)
FISCAL_DIAGNOSIS = (
    "A dívida pública bruta cresceu de forma acelerada na última década e já compromete "
    "parcela relevante do orçamento federal com o pagamento de juros."
)


def _chunk(chunk_id: str, candidate: str, text: str, section: str = "Saúde") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        candidate=candidate,
        party="",
        start_page=1,
        end_page=1,
        section_path=section,
        chunk_type="text",
        text=text,
        token_count=len(text.split()),
        theme="economy_employment",
    )


def _question(qid: str, candidate: str, approved: bool = True) -> GameQuestion:
    return GameQuestion(
        id=qid,
        masked_text=HEALTH_PROPOSAL,
        original_text=HEALTH_PROPOSAL,
        correct_candidate=candidate,
        theme="health",
        approved=approved,
    )


def test_mask_entities_masks_names_parties_and_acronyms() -> None:
    masked = mask_entities(
        "O Presidente Lula e o Partido dos Trabalhadores defendem o PT na saúde.", CANDIDATES
    )
    assert masked == "O [CANDIDATO] e o [PARTIDO] defendem o [PARTIDO] na saúde."


def test_mask_entities_matches_names_in_caps_and_without_accents() -> None:
    assert MASKER.mask("PROPOSTA DE FLÁVIO BOLSONARO") == "PROPOSTA DE [CANDIDATO]"
    assert MASKER.mask("plano de Pablo Marcal") == "plano de [CANDIDATO]"


@pytest.mark.parametrize(
    "text",
    [
        "O Novo PAC prevê obras de saneamento em cidades médias.",
        "Nossa missão é apoiar cada brasileiro na construção do próprio futuro.",
        "Criar o programa Casas da Cidadania nas capitais.",
        "Um novo arcabouço fiscal com metas de resultado primário.",
        "A rodovia federal será concedida em novo leilão.",
    ],
)
def test_mask_entities_leaves_common_words_untouched(text: str) -> None:
    masker = EntityMasker(
        [*CANDIDATES, {"slug": "x", "party": "Cidadania", "party_acronym": "CIDADANIA"}],
        ["Novo", "Missão", "Cidadania"],
    )
    assert masker.mask(text) == text


def test_mask_entities_masks_common_word_parties_in_partisan_context() -> None:
    assert MASKER.mask("Encontrei no partido Novo um projeto.") == (
        "Encontrei no partido [PARTIDO] um projeto."
    )
    assert MASKER.mask("Encontrei no NOVO um partido diferente.") == (
        "Encontrei no [PARTIDO] um partido diferente."
    )
    assert MASKER.mask("As propostas do Partido Missão para o SUS.") == (
        "As propostas do [PARTIDO] para o SUS."
    )


@pytest.mark.parametrize(
    "text",
    ["Vote 22 para mudar o Brasil.", "Confirme o número 13 na urna.", "Legenda nº 30."],
)
def test_mask_entities_masks_ballot_numbers_in_electoral_context(text: str) -> None:
    assert "[NÚMERO]" in MASKER.mask(text)


@pytest.mark.parametrize(
    "text",
    [
        "Construir 13 hospitais regionais até 2030.",
        "Cumprir a Lei nº 13.415 do novo ensino médio.",
        "Garantir o 13º salário dos aposentados.",
        "Reduzir em 22% o custo da energia elétrica.",
    ],
)
def test_mask_entities_keeps_ordinary_numbers(text: str) -> None:
    assert MASKER.mask(text) == text


def test_mask_entities_keeps_bill_numbers_that_reuse_party_acronyms() -> None:
    text = "Aprovar o PL 2159/2021 e o PL nº 2.780/2024 sobre licenciamento ambiental."
    assert MASKER.mask(text) == text
    assert contains_mask_token(MASKER.mask("O PL defende a redução de impostos."))


def test_shared_party_and_number_mask_identically_for_both_candidates() -> None:
    text = "O PRTB, número 28, propõe ampliar a rede de creches."
    assert MASKER.mask(text) == "O [PARTIDO], número [NÚMERO], propõe ampliar a rede de creches."


def test_find_identity_leak_is_whole_word_and_hyphen_insensitive() -> None:
    terms = ("Pé-de-Meia", "Desenrola", "governo anterior")
    assert find_identity_leak("Ampliar o pé de meia para o ensino técnico.", terms) == "Pé-de-Meia"
    assert find_identity_leak("O Governo Anterior abandonou as obras.", terms) == (
        "governo anterior"
    )
    assert find_identity_leak("Desenrolar a burocracia das licenças ambientais.", terms) is None


def test_find_identity_leak_matches_acronyms_case_sensitively() -> None:
    assert find_identity_leak("O FATO integrará as polícias.", ("FATO",)) == "FATO"
    assert find_identity_leak("Isso de fato reduz a fila do SUS.", ("FATO",)) is None


def test_denylist_patterns_catch_cross_references() -> None:
    denylist = GameDenylist(global_patterns=(r"\b(?:eixo|projeto|missão|tema)\s+\d+",))
    assert denylist.find_leak("Integrar ao programa de qualificação do Eixo 2.", "lula")
    assert denylist.find_leak("Ampliar a qualificação profissional nos estados.", "lula") is None


def test_denylist_candidate_terms_apply_only_to_their_candidate() -> None:
    assert "Minas Gerais" in DENYLIST.terms_for("zema")
    assert "Minas Gerais" not in DENYLIST.terms_for("lula")
    assert "nosso governo" in DENYLIST.terms_for("renan-santos")


def test_project_denylist_loads_with_global_and_candidate_terms() -> None:
    denylist = load_game_denylist()
    assert "governo anterior" in denylist.global_terms
    assert "Vanessa Portugal" in denylist.terms_for("hertz-dias")
    candidate_slugs = {c["slug"] for c in _project_candidates()}
    assert set(denylist.candidate_terms) <= candidate_slugs


def _project_candidates() -> list[dict[str, object]]:
    from democracia.game.build_questions import load_candidate_configs

    return load_candidate_configs(PROJECT_ROOT / "config" / "candidates.yaml")


def test_split_blocks_groups_lists_under_titles_and_rejoins_broken_sentences() -> None:
    text = (
        "**1.1 Rede nacional de proteção à mulher**\n"
        "- Atendimento integrado e humanizado\n\n"
        "- Integração entre saúde, assistência,\n"
        "- segurança e justiça\n\n"
        "A rede funcionará em todas as capitais e\n\n"
        "nas cidades com mais de cem mil habitantes."
    )
    blocks = split_blocks(text)
    assert [b.kind for b in blocks] == ["heading", "list", "paragraph"]
    assert blocks[1].title == "Rede nacional de proteção à mulher"
    assert blocks[1].lines[1] == "Integração entre saúde, assistência, segurança e justiça"
    assert blocks[2].lines[0].endswith("com mais de cem mil habitantes.")


def test_split_blocks_treats_bare_action_lines_as_list_items() -> None:
    blocks = split_blocks(
        "**Cooperativismo**\nLançar programa nacional de cooperativas produtivas\nTurismo"
    )
    assert [b.kind for b in blocks] == ["heading", "list", "paragraph"]
    assert blocks[1].lines == ("Lançar programa nacional de cooperativas produtivas",)


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        (Block("heading", ("Saúde pública",)), "heading_only"),
        (Block("markup", ("|Meta|2027|",)), "markup_or_garbage"),
        (
            Block(
                "paragraph",
                ("Indicadores sugeridos: tempo de espera; cobertura vacinal; absenteísmo.",),
            ),
            "style_template",
        ),
        (
            Block("paragraph", ("Por que funciona: a fila cai quando a regulação é digital.",)),
            "style_template",
        ),
        (
            Block("paragraph", ("Meta: reduzir em 30% o tempo de espera por cirurgia.",)),
            "style_template",
        ),
        (
            Block(
                "paragraph", ("e ampliar a rede de atenção primária nos municípios do interior.",)
            ),
            "truncated",
        ),
        (
            Block(
                "paragraph", ("Ampliar a cobertura vacinal infantil com busca ativa nas escolas",)
            ),
            "truncated",
        ),
        (
            Block(
                "paragraph", ("Garantir a formação dos tra “£ lhadores da saúde em todo o país.",)
            ),
            "markup_or_garbage",
        ),
        (
            Block(
                "paragraph",
                ("Ampliar o ensino técnico. integrado ao médio nas redes estaduais de ensino.",),
            ),
            "markup_or_garbage",
        ),
        (
            Block("paragraph", ("O governo Lula instituiu o programa de vacinação nas escolas.",)),
            "mask_token",
        ),
        (
            Block("paragraph", ("No atual mandato ampliamos a rede de hospitais universitários.",)),
            "denylist",
        ),
    ],
)
def test_evaluate_block_rejection_rules(block: Block, reason: str) -> None:
    passage, rejection = evaluate_block(block, "lula", MASKER, DENYLIST)
    assert passage is None
    assert rejection == reason


def test_evaluate_block_drops_glued_slide_items_but_keeps_the_list() -> None:
    kept = (
        "Implantar programa nacional de recuperação de nascentes",
        "Regulamentar o mercado brasileiro de carbono",
        "Ampliar a fiscalização do comércio ilegal de animais silvestres",
    )
    glued = "Combater o desmatamento ilegal Criar política de pagamento por serviços ambientais"
    block = Block("list", (kept[0], glued, *kept[1:]))
    passage, rejection = evaluate_block(block, "pablo-marcal", MASKER, DENYLIST)
    assert rejection is None
    assert passage is not None
    assert passage.text == "\n".join(f"- {item}." for item in kept)


def test_evaluate_block_rejects_lists_shorter_than_three_items() -> None:
    block = Block("list", ("Ampliar a rede de creches", "Construir escolas em tempo integral"))
    assert evaluate_block(block, "lula", MASKER, DENYLIST) == (None, "short_list")


def test_evaluate_block_rejects_a_list_continuing_a_cut_sentence() -> None:
    block = Block(
        "list",
        ("Formação prática;", "Mentoria com empresários locais;", "Criação de negócios reais."),
        title="serão espaços de",
    )
    assert evaluate_block(block, "augusto-cury", MASKER, DENYLIST) == (None, "truncated")


@pytest.mark.parametrize(
    "text",
    [
        "Garantir o direito dos trabalhadores A destruição do SUS precisa ser revertida.",
        "Ampliar o atendimento do idoso A fila de cirurgias será reduzida pela metade.",
        "PROGRAMA NACIONAL DE SAÚDE DA FAMÍLIA Ampliar equipes completas nas periferias.",
    ],
)
def test_evaluate_block_rejects_spliced_sentences_and_banners(text: str) -> None:
    block = Block("paragraph", (text,))
    assert evaluate_block(block, "lula", MASKER, DENYLIST) == (None, "markup_or_garbage")


def test_candidate_denylist_applies_only_to_own_excerpts() -> None:
    block = Block("paragraph", ("Aprimorar a focalização do Pé-de-Meia com metas de frequência.",))
    _, lula_reason = evaluate_block(block, "lula", MASKER, DENYLIST)
    zema_passage, zema_reason = evaluate_block(block, "zema", MASKER, DENYLIST)
    assert lula_reason == "denylist"
    assert zema_reason is None
    assert zema_passage is not None


@pytest.mark.parametrize(
    "text",
    [
        "Criar o Fundo Nacional de Saneamento.",
        "Vamos ampliar a cobertura vacinal.",
        "Garantiremos merenda escolar de qualidade.",
        "O governo criará centros de especialidades.",
        "Os hospitais regionais serão ampliados.",
        "Revogação do teto de gastos para a educação",
        "Defendemos a redução da jornada de trabalho.",
    ],
)
def test_proposal_score_detects_proposal_markers(text: str) -> None:
    assert proposal_score(text) >= 1


def test_proposal_score_is_zero_for_diagnosis() -> None:
    assert proposal_score(FISCAL_DIAGNOSIS) == 0


def test_extract_excerpt_rejects_diagnosis_and_keeps_proposals() -> None:
    rejections: Counter[str] = Counter()
    assert extract_excerpt(FISCAL_DIAGNOSIS, "lula", MASKER, DENYLIST, rejections) is None
    assert rejections["no_proposal_signal"] == 1

    text = f"**Saúde**\n{FISCAL_DIAGNOSIS}\n\n{HEALTH_PROPOSAL}"
    passage = extract_excerpt(text, "lula", MASKER, DENYLIST, Counter())
    assert passage is not None
    assert HEALTH_PROPOSAL in passage.text


def test_extract_excerpt_rejects_short_runs() -> None:
    rejections: Counter[str] = Counter()
    passage = extract_excerpt(
        "Criar o Fundo Nacional de Saneamento.", "lula", MASKER, DENYLIST, rejections
    )
    assert passage is None
    assert rejections["too_short"] == 1


def test_extract_excerpt_rejects_runs_opening_with_a_connector() -> None:
    rejections: Counter[str] = Counter()
    text = f"Por isso, vamos {HEALTH_PROPOSAL[0].lower()}{HEALTH_PROPOSAL[1:]}"
    assert extract_excerpt(text, "lula", MASKER, DENYLIST, rejections) is None
    assert rejections["connector_start"] == 1


def test_extract_excerpt_accepts_only_one_sentence_of_lead_in() -> None:
    one_sentence = f"{FISCAL_DIAGNOSIS}\n\n{HEALTH_PROPOSAL}"
    passage = extract_excerpt(one_sentence, "lula", MASKER, DENYLIST, Counter())
    assert passage is not None
    assert passage.text.startswith("A dívida pública")

    two_sentences = f"{FISCAL_DIAGNOSIS} A arrecadação caiu em 2025.\n\n{HEALTH_PROPOSAL}"
    passage = extract_excerpt(two_sentences, "lula", MASKER, DENYLIST, Counter())
    assert passage is not None
    assert passage.text == HEALTH_PROPOSAL


def test_extract_excerpt_ends_runs_at_numbered_sub_headings() -> None:
    text = f"**1. Saúde da família**\n{HEALTH_PROPOSAL}\n**2. Creches**\n{EDUCATION_PROPOSAL}"
    passage = extract_excerpt(text, "lula", MASKER, DENYLIST, Counter())
    assert passage is not None
    assert not (HEALTH_PROPOSAL in passage.text and EDUCATION_PROPOSAL in passage.text)


def test_extract_excerpt_never_stitches_across_a_rejected_block() -> None:
    text = f"{HEALTH_PROPOSAL}\n\nNo nosso governo a fila caiu pela metade.\n\n{EDUCATION_PROPOSAL}"
    passage = extract_excerpt(text, "lula", MASKER, DENYLIST, Counter())
    assert passage is not None
    assert "nosso governo" not in passage.text
    assert not (HEALTH_PROPOSAL in passage.text and EDUCATION_PROPOSAL in passage.text)


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ("Plano de Governo > Diagnóstico", True),
        ("PLANO > DIAGNÓSTICO DO BRASIL", True),
        ("TEMA 7 · AGRONEGÓCIO > Diagnóstico", True),
        ("SUMÁRIO > Indicadores de acompanhamento", True),
        ("Eixo 1 — Reforma tributária > 1.10 Metas", True),
        ("PROJETO 11 > Principais atribuições", True),
        ("MARÇAL PRESIDENTE > ROTEIRO > RESPONSABILIDADE FISCAL", True),
        ("INTRODUÇÃO", True),
        ("INTRODUÇÃO > h) Sistema penitenciário e ressocialização", False),
        ("PLANO > 5. Saúde > 5.2 Prevenção e diagnóstico precoce", False),
        ("TEMA 25 · SAÚDE > Diagnóstico precoce da doença coronariana", False),
        ("Saúde > Propostas para 2027–2030", False),
    ],
)
def test_is_non_proposal_section(section: str, expected: bool) -> None:
    assert is_non_proposal_section(section) is expected


def test_resolve_theme_matches_whole_words_only() -> None:
    text = "Metas sustentadas pela agricultura familiar e pelo produtor rural."
    assert resolve_theme(text, "Plano", THEMES) == "agriculture_agrarian"


def test_resolve_theme_prefers_the_deepest_heading() -> None:
    text = "Reformar escolas e ampliar o ensino integral com recursos do orçamento."
    assert resolve_theme(text, "Economia > Política fiscal", THEMES) == "taxes_fiscal"
    assert resolve_theme(text, "Economia > Educação básica", THEMES) == "education"


def test_resolve_theme_counts_plural_keywords() -> None:
    assert resolve_theme("Construir hospitais regionais.", "Plano", THEMES) == "health"


def test_project_themes_map_foreign_policy_and_prevention() -> None:
    themes = load_theme_configs()
    assert resolve_theme("Combater as investidas imperialistas da OTAN.", "Plano", themes) == (
        "foreign_policy_defense"
    )
    assert resolve_theme("Promover a cultura do autocuidado e da prevenção.", "Plano", themes) == (
        "health"
    )
    assert resolve_theme("Garantir o direito de defesa do acusado.", "Plano", themes) != (
        "foreign_policy_defense"
    )


def test_resolve_theme_falls_back_to_others() -> None:
    assert resolve_theme("Fortalecer a diplomacia regional.", "Plano", THEMES) == "others"


def test_assemble_caps_each_candidate_without_levelling_pools() -> None:
    chunks = [
        _chunk("l1", "lula", HEALTH_PROPOSAL, "Saúde"),
        _chunk("l2", "lula", EDUCATION_PROPOSAL, "Educação"),
        _chunk(
            "l3",
            "lula",
            "Concluir a duplicação da rodovia federal entre os portos do Norte e a ferrovia de "
            "integração para reduzir o custo do frete agrícola até 2030.",
            "Infraestrutura",
        ),
        _chunk("z1", "zema", EDUCATION_PROPOSAL.replace("zero", "0"), "Educação"),
        _chunk("z2", "zema", HEALTH_PROPOSAL.replace("periferias", "regiões"), "Saúde"),
    ]
    candidates = [CANDIDATES[0], CANDIDATES[2]]
    uncapped = assemble_game_questions(chunks, candidates, THEMES, DENYLIST, max_per_candidate=12)
    assert uncapped.eligible_per_candidate == {"lula": 3, "zema": 2}
    assert uncapped.selected_per_candidate == {"lula": 3, "zema": 2}

    capped = assemble_game_questions(chunks, candidates, THEMES, DENYLIST, max_per_candidate=2)
    assert Counter(q.correct_candidate for q in capped.questions) == {"lula": 2, "zema": 2}
    assert all(q.approved for q in capped.questions)
    assert all(not contains_mask_token(q.masked_text) for q in capped.questions)


def test_assemble_skips_reviewed_rejections() -> None:
    chunks = [
        _chunk("l1", "lula", HEALTH_PROPOSAL, "Saúde"),
        _chunk("l2", "lula", EDUCATION_PROPOSAL, "Educação"),
    ]
    result = assemble_game_questions(
        chunks,
        [CANDIDATES[0]],
        THEMES,
        DENYLIST,
        reviewed_rejections={"q_l1": "depends on the previous paragraph"},
    )
    assert [q.id for q in result.questions] == ["q_l2"]
    assert result.rejections["reviewed_reject"] == 1


def test_load_reviewed_rejections_requires_a_reason(tmp_path: Path) -> None:
    valid = tmp_path / "valid.yaml"
    valid.write_text(
        "rejected:\n  - id: q_l1\n    reason: diagnosis, not a proposal\n", encoding="utf-8"
    )
    assert load_reviewed_rejections(valid) == {"q_l1": "diagnosis, not a proposal"}

    missing_reason = tmp_path / "missing.yaml"
    missing_reason.write_text("rejected:\n  - id: q_l1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reason"):
        load_reviewed_rejections(missing_reason)


def test_project_reviewed_rejections_load() -> None:
    rejected = load_reviewed_rejections()
    assert all(qid.startswith("q_") and reason for qid, reason in rejected.items())


def test_assemble_raises_when_a_candidate_has_no_eligible_excerpt() -> None:
    chunks = [
        _chunk("l1", "lula", HEALTH_PROPOSAL),
        _chunk("z1", "zema", FISCAL_DIAGNOSIS),
    ]
    with pytest.raises(ValueError, match="zema"):
        assemble_game_questions(chunks, [CANDIDATES[0], CANDIDATES[2]], THEMES, DENYLIST, 4)


def test_assemble_records_rejections_and_skips_tables() -> None:
    table = _chunk("t1", "lula", "|Meta|2027|\n|---|---|\n|Leitos|500|")
    table = table.model_copy(update={"chunk_type": "table"})
    chunks = [
        table,
        _chunk("l1", "lula", HEALTH_PROPOSAL),
        _chunk("l2", "lula", "No nosso governo ampliamos o SUS em todas as regiões do país."),
        _chunk("d1", "lula", HEALTH_PROPOSAL, "Plano > Diagnóstico"),
    ]
    result = assemble_game_questions(chunks, [CANDIDATES[0]], THEMES, DENYLIST, 4)
    assert result.rejections["table"] == 1
    assert result.rejections["denylist"] == 1
    assert result.rejections["non_proposal_section"] == 1
    assert len(result.questions) == 1


def test_assemble_rejects_excerpts_naming_the_shared_party() -> None:
    chunks = [
        _chunk(
            "a1",
            "leonardo-avalanche",
            f"O PRTB vai {HEALTH_PROPOSAL[0].lower()}{HEALTH_PROPOSAL[1:]}",
        ),
        _chunk("a2", "leonardo-avalanche", EDUCATION_PROPOSAL),
        _chunk("p1", "pablo-marcal", HEALTH_PROPOSAL),
    ]
    result = assemble_game_questions(chunks, CANDIDATES[4:], THEMES, DENYLIST, 4)
    assert result.rejections["mask_token"] == 1
    assert all("PRTB" not in q.masked_text for q in result.questions)
    assert {q.source["party"] for q in result.questions} == {"PRTB"}


def test_game_state_scoring_and_theme_breakdown() -> None:
    state = GameState(total_rounds=2)
    health = _question("q1", "lula")
    education = _question("q2", "zema").model_copy(update={"theme": "education"})

    assert state.record_guess(health, "lula").is_correct is True
    assert state.record_guess(education, "flavio-bolsonaro").is_correct is False
    assert state.score == 1
    assert state.is_finished is True
    assert state.get_theme_breakdown() == {
        "health": {"correct": 1, "total": 1},
        "education": {"correct": 0, "total": 1},
    }


def test_select_game_questions_is_deterministic_and_allows_repeated_candidates() -> None:
    questions = [_question(f"q_{c}_{i}", c) for c in ("lula", "zema") for i in range(10)]
    first = select_game_questions(questions, num_questions=10, seed=7)
    second = select_game_questions(questions, num_questions=10, seed=7)
    assert [q.id for q in first] == [q.id for q in second]
    assert len({q.id for q in first}) == 10
    assert max(Counter(q.correct_candidate for q in first).values()) > 1


def test_select_game_questions_draws_candidates_uniformly() -> None:
    questions = [_question(f"l{i}", "lula") for i in range(30)] + [
        _question(f"z{i}", "zema") for i in range(3)
    ]
    first_picks = Counter(
        select_game_questions(questions, num_questions=1, seed=seed)[0].correct_candidate
        for seed in range(2000)
    )
    assert 900 <= first_picks["zema"] <= 1100


def test_select_game_questions_never_repeats_a_question() -> None:
    questions = [_question("l0", "lula")] + [_question(f"z{i}", "zema") for i in range(9)]
    for seed in range(50):
        selected = select_game_questions(questions, num_questions=6, seed=seed)
        assert len({q.id for q in selected}) == 6


def test_select_game_questions_never_uses_unapproved_questions() -> None:
    questions = [_question(f"a{i}", "lula") for i in range(3)] + [
        _question(f"u{i}", "zema", approved=False) for i in range(10)
    ]
    selected = select_game_questions(questions, num_questions=3, seed=1)
    assert {q.id for q in selected} == {"a0", "a1", "a2"}
    with pytest.raises(ValueError, match="approved"):
        select_game_questions(questions, num_questions=4, seed=1)


def test_load_game_questions_surfaces_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_game_questions(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("[{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_game_questions(broken)


def test_build_game_questions_writes_and_reloads(tmp_path: Path) -> None:
    chunks = [
        _chunk("l1", "lula", HEALTH_PROPOSAL, "Saúde"),
        _chunk("z1", "zema", EDUCATION_PROPOSAL, "Educação"),
    ]
    out_file = tmp_path / "game" / "questions.json"
    with (
        patch("democracia.game.build_questions.load_indexed_chunks", return_value=chunks),
        patch(
            "democracia.game.build_questions.load_candidate_configs",
            return_value=[CANDIDATES[0], CANDIDATES[2]],
        ),
        patch("democracia.game.build_questions.load_theme_configs", return_value=THEMES),
        patch("democracia.game.build_questions.load_game_denylist", return_value=DENYLIST),
        patch("democracia.game.build_questions.load_reviewed_rejections", return_value={}),
    ):
        questions = build_game_questions(output_path=out_file, max_per_candidate=2)

    assert len(questions) == 2
    loaded = load_game_questions(out_file)
    assert [q.id for q in loaded] == [q.id for q in questions]
    assert {q.theme for q in loaded} == {"health", "education"}


def test_build_game_questions_requires_indexed_chunks(tmp_path: Path) -> None:
    with (
        patch("democracia.game.build_questions.load_indexed_chunks", return_value=[]),
        pytest.raises(FileNotFoundError),
    ):
        build_game_questions(output_path=tmp_path / "questions.json")


@pytest.mark.parametrize(
    ("slug", "text"),
    [
        ("lula", "Ampliar o Supercentro Brasil para atender mais famílias do campo."),
        ("lula", "Fortalecer o PRONERA com vagas de ensino superior em assentamentos."),
        ("lula", "Expandir o Programa Cisternas no semiárido com reservatórios familiares."),
        ("zema", "Ampliar o Criança Feliz para visitas domiciliares a gestantes e bebês."),
        (
            "flavio-bolsonaro",
            "Instituir a Casa Segura para Envelhecer com reformas de baixo custo em moradias.",
        ),
    ],
)
def test_project_denylist_rejects_signature_programs(slug: str, text: str) -> None:
    denylist = load_game_denylist()
    assert denylist.find_leak(text, slug) is not None
    block = Block("paragraph", (text,))
    assert evaluate_block(block, slug, MASKER, denylist)[1] == "denylist"


def test_masker_flags_party_acronym_followed_by_a_number() -> None:
    assert MASKER.has_ambiguous_identifier("Aprovar o PL 473/2026 sobre modernização industrial.")
    assert MASKER.has_ambiguous_identifier("Regulamentar o PL nº 2.780/2024 do fundo mineral.")
    assert not MASKER.has_ambiguous_identifier("Apoiar a modernização industrial nos estados.")


def test_evaluate_block_rejects_ambiguous_bill_identifiers() -> None:
    text = (
        "Aprovar o PL 473/2026 para modernizar o parque industrial e ampliar "
        "o crédito às empresas exportadoras."
    )
    block = Block("paragraph", (text,))
    assert evaluate_block(block, "lula", MASKER, DENYLIST) == (None, "ambiguous_identifier")


def test_list_items_share_one_punctuation_style() -> None:
    semicolons = Block(
        "list",
        (
            "Reduzir as filas de cirurgias eletivas;",
            "Ampliar o horário das UBS;",
            "Contratar médicos",
        ),
        "Saúde",
    )
    periods = Block(
        "list",
        (
            "Reduzir as filas de cirurgias eletivas.",
            "Ampliar o horário das UBS.",
            "Contratar médicos.",
        ),
        "Saúde",
    )
    first, _ = evaluate_block(semicolons, "lula", MASKER, DENYLIST)
    second, _ = evaluate_block(periods, "lula", MASKER, DENYLIST)
    assert first is not None and second is not None
    assert first.text == second.text
