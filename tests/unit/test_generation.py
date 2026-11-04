import json

from democracia.generation.llm_client import FakeLLMClient
from democracia.generation.verify import verify_answer
from democracia.schemas import Chunk, Citation, GeneratedAnswer, RetrievedChunk, Statement


def _make_retrieved_chunk(
    chunk_id: str,
    text: str,
    candidate: str = "silva-2026",
    theme: str = "saude",
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate=candidate,
        party="Partido da Democracia",
        start_page=12,
        end_page=12,
        section_path="Plano de Governo / Diretrizes",
        chunk_type="text",
        text=text,
        token_count=len(text.split()),
        theme=theme,
    )
    return RetrievedChunk(chunk=chunk, rerank_score=0.95)


def test_verify_answer_exact_match_accepted() -> None:
    chunk_text = (
        "Pretendemos construir vinte novas Unidades Básicas de Saúde "
        "integradas na região metropolitana."
    )
    retrieved = [_make_retrieved_chunk("chunk_saude_01", chunk_text)]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Construção de 20 novas UBS na região metropolitana.",
                citations=[
                    Citation(
                        chunk_id="chunk_saude_01",
                        literal_excerpt=(
                            "construir vinte novas Unidades Básicas de Saúde integradas"
                        ),
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert discarded_count == 0
    assert verified[0].text == "Construção de 20 novas UBS na região metropolitana."
    assert len(verified[0].citations) == 1
    assert verified[0].citations[0].chunk_id == "chunk_saude_01"


def test_verify_answer_fuzzy_match_accepted() -> None:
    chunk_text = (
        "Investimento prioritário na reforma estrutural das escolas técnicas estaduais "
        "com laboratórios modernos."
    )
    retrieved = [_make_retrieved_chunk("chunk_edu_01", chunk_text, theme="educacao")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Reforma estrutural de escolas técnicas com novos laboratórios.",
                citations=[
                    Citation(
                        chunk_id="chunk_edu_01",
                        literal_excerpt=(
                            "reforma estrutural das escolas tecnicas estaduais com laboratoris"
                        ),
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert discarded_count == 0
    assert verified[0].citations[0].literal_excerpt == (
        "reforma estrutural das escolas tecnicas estaduais com laboratoris"
    )


def test_verify_answer_rejects_missing_chunk_id() -> None:
    chunk_text = "Ampliação da frota de transporte público elétrico em corredores prioritários."
    retrieved = [_make_retrieved_chunk("chunk_transp_01", chunk_text, theme="transporte")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Expansão de ônibus elétricos no sistema de transporte coletivo.",
                citations=[
                    Citation(
                        chunk_id="chunk_nonexistent_99",
                        literal_excerpt="transporte público elétrico em corredores prioritários",
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 0
    assert discarded_count == 1


def test_verify_answer_rejects_short_excerpt() -> None:
    chunk_text = (
        "Criação de centros especializados de atendimento para jovens em vulnerabilidade social."
    )
    retrieved = [_make_retrieved_chunk("chunk_assist_01", chunk_text, theme="assistencia_social")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Atendimento específico para juventude vulnerável.",
                citations=[
                    Citation(
                        chunk_id="chunk_assist_01",
                        literal_excerpt="centros de apoio",
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 0
    assert discarded_count == 1


def test_verify_answer_rejects_hallucinated_excerpt() -> None:
    chunk_text = "Modernização dos sistemas de saneamento básico e tratamento de efluentes urbanos."
    retrieved = [_make_retrieved_chunk("chunk_saneamento_01", chunk_text, theme="infraestrutura")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Privatização imediata de todas as concessionárias públicas estaduais.",
                citations=[
                    Citation(
                        chunk_id="chunk_saneamento_01",
                        literal_excerpt=(
                            "privatização imediata de todas as concessões públicas do estado"
                        ),
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 0
    assert discarded_count == 1


def test_verify_answer_multiple_statements_partial_discard() -> None:
    chunk_text = (
        "Instituição do programa de formação continuada para professores da "
        "rede pública de ensino fundamental."
    )
    retrieved = [_make_retrieved_chunk("chunk_edu_02", chunk_text, theme="educacao")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Formação continuada voltada a docentes da rede fundamental.",
                citations=[
                    Citation(
                        chunk_id="chunk_edu_02",
                        literal_excerpt=(
                            "programa de formação continuada para professores da rede pública"
                        ),
                    )
                ],
            ),
            Statement(
                text="Aumento salarial linear de 50 por cento no primeiro mês de mandato.",
                citations=[
                    Citation(
                        chunk_id="chunk_edu_02",
                        literal_excerpt=(
                            "aumento salarial linear de 50 por cento para todos os servidores"
                        ),
                    )
                ],
            ),
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert discarded_count == 1
    assert verified[0].text == "Formação continuada voltada a docentes da rede fundamental."


def test_verify_answer_filters_invalid_citation_within_statement() -> None:
    chunk_text = (
        "Implantação de prontuário eletrônico unificado em toda a rede de atenção primária."
    )
    retrieved = [_make_retrieved_chunk("chunk_saude_02", chunk_text, theme="saude")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Unificação de prontuários eletrônicos na atenção primária.",
                citations=[
                    Citation(
                        chunk_id="chunk_saude_02",
                        literal_excerpt="implantação de prontuário eletrônico unificado",
                    ),
                    Citation(
                        chunk_id="chunk_saude_02",
                        literal_excerpt="curto",
                    ),
                    Citation(
                        chunk_id="chunk_unknown",
                        literal_excerpt="trecho de chunk inexistente com mais de vinte caracteres",
                    ),
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert discarded_count == 0
    assert len(verified[0].citations) == 1
    assert (
        verified[0].citations[0].literal_excerpt == "implantação de prontuário eletrônico unificado"
    )


def test_fake_llm_client_default_response() -> None:
    client = FakeLLMClient()
    messages = [{"role": "user", "content": "Qual a proposta para a segurança pública?"}]

    raw = client.generate(messages)
    data = json.loads(raw)

    assert data["no_base"] is True
    assert data["statements"] == []
    assert client.calls == [messages]


def test_fake_llm_client_structured_response() -> None:
    expected_answer = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Expansão do policiamento comunitário em áreas de maior vulnerabilidade.",
                citations=[
                    Citation(
                        chunk_id="chunk_sec_01",
                        literal_excerpt=(
                            "policiamento comunitário integrado em áreas de maior vulnerabilidade"
                        ),
                    )
                ],
            )
        ],
    )
    client = FakeLLMClient(responses=[expected_answer.model_dump_json()])
    messages = [{"role": "user", "content": "Quais propostas para segurança?"}]

    raw = client.generate(messages, schema=GeneratedAnswer)
    parsed = GeneratedAnswer.model_validate_json(raw)

    assert parsed == expected_answer
    assert client.calls == [messages]


def test_answer_pipeline_abstains_when_gate_fails() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    fake_retrieved = [_make_retrieved_chunk("chunk_1", "Algum texto sobre saneamento")]
    fake_retrieved[0].rerank_score = -0.10  # Below gate_threshold of 0.05

    with patch("democracia.generation.pipeline.search", return_value={"lula": fake_retrieved}):
        result = answer("Qual a proposta sobre saneamento?", candidates=["lula"])

    assert result.abstain is True
    assert "não aborda o tema" in (result.abstain_reason or "")
    assert result.verified_statements == []


def test_answer_pipeline_successful_generation() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    chunk_text = "Construiremos vinte novas Unidades Básicas de Saúde integradas na região."
    fake_retrieved = [_make_retrieved_chunk("chunk_saude_01", chunk_text)]
    fake_retrieved[0].rerank_score = 0.85

    valid_generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Construção de 20 novas Unidades Básicas de Saúde.",
                citations=[
                    Citation(
                        chunk_id="chunk_saude_01",
                        literal_excerpt="construiremos vinte novas Unidades Básicas de Saúde",
                    )
                ],
            )
        ],
    )
    fake_client = FakeLLMClient(responses=[valid_generated.model_dump_json()])

    with patch("democracia.generation.pipeline.search", return_value={"lula": fake_retrieved}):
        result = answer("Propostas de saúde?", candidates=["lula"], client=fake_client)

    assert result.abstain is False
    assert len(result.verified_statements) == 1
    assert result.verified_statements[0].citations[0].chunk_id == "chunk_saude_01"


def test_build_generation_messages_prompt_version_and_guidelines() -> None:
    from democracia.generation.prompts import (
        PROMPT_VERSION,
        SYSTEM_PROMPT,
        build_generation_messages,
    )

    assert PROMPT_VERSION == "1.1.0"
    assert "NUNCA gere afirmações genéricas" in SYSTEM_PROMPT

    chunk_text = "Construiremos vinte novas Unidades Básicas de Saúde integradas na região."
    fake_retrieved = [_make_retrieved_chunk("chunk_saude_01", chunk_text)]
    messages = build_generation_messages("Quais as propostas de saúde?", fake_retrieved)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "propostas concretas" in messages[1]["content"]
