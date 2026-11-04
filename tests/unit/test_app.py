from __future__ import annotations

from democracia.app.helpers import format_answer_markdown, rewrite_query
from democracia.generation.llm_client import FakeLLMClient
from democracia.schemas import Answer, Citation, Statement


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
    assert "2 afirmação(ões) gerada(s) foram descartadas" in result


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
    assert "1 afirmação(ões) sem citação comprovada" in formatted


def test_rewrite_query_without_history() -> None:
    query = "Quais as propostas para segurança pública?"
    result = rewrite_query(query, history=[])
    assert result == query


def test_rewrite_query_with_history_and_client() -> None:
    client = FakeLLMClient(
        responses=['"Quais as propostas de Lula e Zema para a segurança pública?"']
    )
    history = [
        {"role": "user", "content": "O que Lula propõe para a segurança?"},
        {"role": "assistant", "content": "Lula propõe policiamento comunitário."},
    ]
    follow_up = "E o Zema?"
    result = rewrite_query(follow_up, history=history, client=client)

    assert result == "Quais as propostas de Lula e Zema para a segurança pública?"
    assert len(client.calls) == 1


def test_rewrite_query_fallback_on_error() -> None:
    class FailingClient:
        def generate(self, *args, **kwargs) -> str:
            raise RuntimeError("API timeout")

    history = [{"role": "user", "content": "Pergunta anterior"}]
    follow_up = "E o outro?"
    result = rewrite_query(follow_up, history=history, client=FailingClient())  # type: ignore[arg-type]
    assert result == follow_up


def test_format_answer_markdown_multiple_candidates() -> None:
    from democracia.schemas import Chunk, RetrievedChunk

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
