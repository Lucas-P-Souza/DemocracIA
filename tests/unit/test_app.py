from __future__ import annotations

from democracia.app.helpers import (
    answer_history_summary,
    format_answer_markdown,
    load_candidates,
)
from democracia.schemas import Answer, Candidate, Chunk, Citation, RetrievedChunk, Statement


def test_format_answer_markdown_abstention() -> None:
    ans = Answer(
        question="Qual a proposta de infraestrutura?",
        abstain=True,
        abstain_reason="O plano não aborda o tema com relevância suficiente.",
        verified_statements=[],
        discarded_statements_count=0,
    )
    result = format_answer_markdown(ans)
    assert "**Abstenção:**" in result
    assert "O plano não aborda" in result


def test_format_answer_markdown_abstention_with_discarded_statements() -> None:
    ans = Answer(
        question="Qual a proposta sobre transporte?",
        abstain=True,
        abstain_reason="Nenhuma citação válida encontrada.",
        verified_statements=[],
        discarded_statements_count=2,
    )
    result = format_answer_markdown(ans)
    assert "2 afirmação(ões) gerada(s) pelo modelo foram descartadas" in result
    assert "verificação automática" in result


def test_format_answer_markdown_verified_statements() -> None:
    statements = [
        Statement(
            text="Construção de cinco novas unidades de saúde.",
            citations=[
                Citation(chunk_id="chunk_a", literal_excerpt="construção de cinco novas unidades"),
            ],
        ),
        Statement(
            text="Reforma estrutural dos postos de atendimento.",
            citations=[
                Citation(chunk_id="chunk_a", literal_excerpt="reforma estrutural dos postos"),
                Citation(chunk_id="chunk_b", literal_excerpt="modernização de equipamentos"),
            ],
        ),
    ]
    ans = Answer(
        question="Quais as metas de saúde?",
        abstain=False,
        abstain_reason=None,
        verified_statements=statements,
        discarded_statements_count=1,
    )

    formatted = format_answer_markdown(ans)
    assert "• Construção de cinco novas unidades de saúde. [1]" in formatted
    assert "• Reforma estrutural dos postos de atendimento. [1][2]" in formatted
    assert "1 afirmação(ões) gerada(s) pelo modelo foram descartadas" in formatted


def test_format_answer_markdown_multiple_candidates() -> None:
    chunk_a = Chunk(
        chunk_id="chk_lula_01",
        candidate="lula",
        party="PT",
        start_page=10,
        end_page=10,
        section_path="Segurança",
        chunk_type="text",
        text="Proposta de segurança integrada.",
        token_count=30,
    )
    chunk_b = Chunk(
        chunk_id="chk_flavio_01",
        candidate="flavio-bolsonaro",
        party="PL",
        start_page=20,
        end_page=20,
        section_path="Fronteiras",
        chunk_type="text",
        text="Proposta de sistema de fronteira.",
        token_count=30,
    )

    statements = [
        Statement(
            text="Fortalecimento do policiamento comunitário.",
            citations=[Citation(chunk_id="chk_lula_01", literal_excerpt="policiamento integrado")],
        ),
        Statement(
            text="Criação do sistema nacional de fronteira.",
            citations=[Citation(chunk_id="chk_flavio_01", literal_excerpt="sistema de fronteira")],
        ),
    ]

    ans = Answer(
        question="O que os candidatos propõem para a segurança?",
        abstain=False,
        abstain_reason=None,
        verified_statements=statements,
        sources=[RetrievedChunk(chunk=chunk_a), RetrievedChunk(chunk=chunk_b)],
    )

    formatted = format_answer_markdown(ans)
    assert "### Lula (PT)" in formatted or "### LULA" in formatted
    assert "### Flávio Bolsonaro (PL)" in formatted or "### FLAVIO-BOLSONARO" in formatted
    assert "• Fortalecimento do policiamento comunitário. [1]" in formatted
    assert "• Criação do sistema nacional de fronteira. [2]" in formatted


def test_format_answer_markdown_lists_discard_reasons() -> None:
    ans = Answer(
        question="Quais as propostas para o ensino médio?",
        abstain=True,
        abstain_reason="Nenhuma afirmação verificável.",
        discarded_statements_count=3,
        discard_reasons={"unverified_citation": 1, "topic_drift": 2},
    )
    result = format_answer_markdown(ans)
    assert "1 citação não encontrada literalmente no plano" in result
    assert "2 fora do tema da pergunta" in result
    assert "sem citação comprovada" not in result


def test_load_candidates_sorted_by_ballot_name_with_status() -> None:
    candidates = load_candidates()
    names = [c.ballot_name or c.name for c in candidates]
    assert names[0] == "Clariana Barão"
    assert names.index("Flávio Bolsonaro") < names.index("Lula") < names.index("Romeu Zema")

    by_slug = {c.slug: c for c in candidates}
    assert by_slug["pablo-marcal"].status == "rejected"
    assert by_slug["leonardo-avalanche"].status == "withdrawn"
    assert by_slug["leonardo-avalanche"].status_note
    assert by_slug["lula"].status == "registered"
    assert by_slug["lula"].status_note is None


def test_format_answer_markdown_shows_status_note() -> None:
    marcal = Candidate(
        slug="pablo-marcal",
        name="Pablo Henrique Costa Marçal",
        ballot_name="Pablo Marçal",
        party="Partido Renovador Trabalhista Brasileiro",
        party_acronym="PRTB",
        pdf_filename="pablo-marcal.pdf",
        status="rejected",
        status_note="Registro de candidatura indeferido pelo TSE em 11/09/2026",
    )
    chunk = Chunk(
        chunk_id="chk_marcal_01",
        candidate="pablo-marcal",
        party="PRTB",
        start_page=4,
        end_page=4,
        section_path="Educação",
        chunk_type="text",
        text="Implantar escolas de tempo integral em todos os municípios.",
        token_count=12,
    )
    ans = Answer(
        question="O que Pablo Marçal propõe para a educação?",
        abstain=False,
        verified_statements=[
            Statement(
                candidate="pablo-marcal",
                text="Implantação de escolas de tempo integral.",
                citations=[
                    Citation(chunk_id="chk_marcal_01", literal_excerpt="escolas de tempo integral")
                ],
            )
        ],
        sources=[RetrievedChunk(chunk=chunk)],
    )

    formatted = format_answer_markdown(ans, {"pablo-marcal": marcal})
    assert "Registro de candidatura indeferido pelo TSE em 11/09/2026" in formatted
    assert "• Implantação de escolas de tempo integral. [1]" in formatted

    summary = answer_history_summary(ans, {"pablo-marcal": marcal})
    assert summary == "Pablo Marçal: Implantação de escolas de tempo integral."


def test_answer_history_summary_is_empty_for_abstention() -> None:
    ans = Answer(
        question="Quais as propostas para o setor aeroportuário?",
        abstain=True,
        abstain_reason="O plano não aborda o tema.",
    )
    assert answer_history_summary(ans, {}) == ""
