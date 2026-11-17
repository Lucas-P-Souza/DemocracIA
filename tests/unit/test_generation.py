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

    assert PROMPT_VERSION == "1.3.0"
    assert "NUNCA gere afirmações genéricas" in SYSTEM_PROMPT

    chunk_text = "Construiremos vinte novas Unidades Básicas de Saúde integradas na região."
    fake_retrieved = [_make_retrieved_chunk("chunk_saude_01", chunk_text)]
    messages = build_generation_messages("Quais as propostas de saúde?", fake_retrieved)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "propostas concretas" in messages[1]["content"]


def test_detect_mentioned_candidates() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import _detect_mentioned_candidates

    fake_metadata = [
        {"slug": "lula", "ballot_name": "Lula", "aliases": ["Luiz Inácio"]},
        {
            "slug": "tarcisio-de-freitas",
            "ballot_name": "Tarcísio de Freitas",
            "aliases": ["Tarcísio"],
        },
        {
            "slug": "flavio-bolsonaro",
            "ballot_name": "Flávio Bolsonaro",
            "aliases": ["Flávio", "Bolsonaro"],
        },
    ]

    with patch(
        "democracia.generation.pipeline._load_candidates_metadata", return_value=fake_metadata
    ):
        detected = _detect_mentioned_candidates(
            "O que Lula e Tarcísio propõem?",
            available_candidates=["lula", "tarcisio-de-freitas", "flavio-bolsonaro"],
        )
        assert set(detected) == {"lula", "tarcisio-de-freitas"}

        detected_none = _detect_mentioned_candidates(
            "Quais as propostas gerais para saúde?",
            available_candidates=["lula", "tarcisio-de-freitas"],
        )
        assert detected_none == []


def test_answer_processes_all_eligible_candidates() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    def _make_candidate_chunk(cand: str, score: float) -> list[RetrievedChunk]:
        c = _make_retrieved_chunk(
            f"chk_{cand}", f"Texto sobre tema do candidato {cand}", candidate=cand
        )
        c.rerank_score = score
        return [c]

    search_return = {
        "c1": _make_candidate_chunk("c1", 0.95),
        "c2": _make_candidate_chunk("c2", 0.90),
        "c3": _make_candidate_chunk("c3", 0.85),
    }

    dummy_statement = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Texto sobre tema do candidato",
                citations=[
                    Citation(
                        chunk_id="chk_c1",
                        literal_excerpt="Texto sobre tema do candidato",
                    )
                ],
            )
        ],
    )
    fake_client = FakeLLMClient(responses=[dummy_statement.model_dump_json()] * 3)

    with patch("democracia.generation.pipeline.search", return_value=search_return):
        result = answer(
            "Quais as propostas para saúde?",
            candidates=["c1", "c2", "c3"],
            client=fake_client,
        )

    assert len(fake_client.calls) == 3
    assert result.abstain is False


def test_unpack_markdown_tables() -> None:
    from democracia.generation.prompts import unpack_markdown_tables

    raw_table = (
        "|**Família**|**Educação**|\n"
        "|---|---|\n"
        "|Programa Família|Alfabetização no 2o ano|\n"
        "|Apoio a pais|Escola em tempo integral|"
    )
    unpacked = unpack_markdown_tables(raw_table)

    assert "[Família]: Programa Família Apoio a pais" in unpacked
    assert "[Educação]: Alfabetização no 2o ano Escola em tempo integral" in unpacked

    plain_text = "Texto comum sem tabelas."
    assert unpack_markdown_tables(plain_text) == plain_text


def test_filter_topic_drift() -> None:
    import numpy as np

    from democracia.generation.verify import filter_topic_drift

    class FakeEmbedder:
        def encode_query(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0])

        def encode_documents(self, texts: list[str]) -> np.ndarray:
            embs = []
            for t in texts:
                if "educacao" in t:
                    embs.append([0.9, 0.1])
                else:
                    embs.append([0.1, 0.9])
            return np.array(embs)

    statements = [
        Statement(
            text="Proposta sobre educacao infantil",
            citations=[Citation(chunk_id="c1", literal_excerpt="trecho de teste sobre educacao")],
        ),
        Statement(
            text="Proposta sobre violencia domestica",
            citations=[Citation(chunk_id="c2", literal_excerpt="trecho de teste sobre violencia")],
        ),
    ]

    kept, discarded = filter_topic_drift(
        statements,
        question="O que propõem para educacao?",
        embedder=FakeEmbedder(),
        min_similarity=0.5,
    )

    assert len(kept) == 1
    assert kept[0].text == "Proposta sobre educacao infantil"
    assert discarded == 1


def test_verify_answer_matches_unpacked_table_column() -> None:
    raw_table = (
        "|**Família**|**Educação**|\n"
        "|---|---|\n"
        "|Programa Família|Alfabetização no 2o ano|\n"
        "|Apoio a pais|Escola em tempo integral|"
    )
    retrieved = [_make_retrieved_chunk("chunk_tbl_01", raw_table, theme="educacao")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Alfabetização focada e ampliação do tempo integral.",
                citations=[
                    Citation(
                        chunk_id="chunk_tbl_01",
                        literal_excerpt="Alfabetização no 2o ano Escola em tempo integral",
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert discarded_count == 0
    assert verified[0].citations[0].literal_excerpt == (
        "Alfabetização no 2o ano Escola em tempo integral"
    )


def test_filter_topic_drift_dual_anchor_retrieval_support() -> None:
    import numpy as np

    from democracia.generation.verify import filter_topic_drift

    class DualAnchorEmbedder:
        def encode_query(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0])

        def encode_documents(self, texts: list[str]) -> np.ndarray:
            # Unit-normalized vector with cosine similarity 0.35 to q_emb [1.0, 0.0]
            y = float(np.sqrt(1.0 - 0.35**2))
            return np.array([[0.35, y]] * len(texts))

    statements = [
        Statement(
            text="Instalação de bloqueadores de sinal celular em presídios",
            citations=[
                Citation(
                    chunk_id="c1",
                    literal_excerpt="Instalação de bloqueadores de sinal celular em presídios",
                )
            ],
        )
    ]

    kept, discarded = filter_topic_drift(
        statements,
        question="O que propõem para segurança pública?",
        embedder=DualAnchorEmbedder(),
        min_similarity=0.40,
    )

    assert len(kept) == 1
    assert discarded == 0


def test_deduplication_and_cross_candidate_attribution() -> None:
    from democracia.generation.pipeline import (
        _is_cross_candidate_attribution,
        _statement_dedup_key,
    )

    k1 = _statement_dedup_key("Lula propõe a criação de um fundo regional de desenvolvimento.")
    k2 = _statement_dedup_key("Lula defende a criação de um fundo regional de desenvolvimento")
    assert k1 == k2

    metadata = [
        {"slug": "lula", "ballot_name": "Lula", "aliases": []},
        {"slug": "flavio-bolsonaro", "ballot_name": "Flávio Bolsonaro", "aliases": ["Bolsonaro"]},
    ]

    assert (
        _is_cross_candidate_attribution(
            "Flávio Bolsonaro propõe corte de tributos", "lula", metadata
        )
        is True
    )
    assert (
        _is_cross_candidate_attribution("Lula propõe expansão do crédito", "lula", metadata)
        is False
    )


def test_clean_statement_text() -> None:
    from democracia.generation.pipeline import _clean_statement_text

    raw = "Samara Martins propõe/defende/reeja a redução da alíquota."
    cleaned = _clean_statement_text(raw)
    assert cleaned == "Samara Martins propõe a redução da alíquota."

    raw2 = "Candidato propõe/defende a reforma."
    assert _clean_statement_text(raw2) == "Candidato propõe a reforma."


def test_answer_only_retains_cited_sources() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    chunk1 = _make_retrieved_chunk("chunk_cited", "Texto com proposta relevante.", candidate="c1")
    chunk1.rerank_score = 0.90
    chunk2 = _make_retrieved_chunk("chunk_uncited", "Texto geral sem proposta.", candidate="c1")
    chunk2.rerank_score = 0.50

    statement = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Candidato propõe proposta relevante.",
                citations=[
                    Citation(
                        chunk_id="chunk_cited",
                        literal_excerpt="Texto com proposta relevante.",
                    )
                ],
            )
        ],
    )
    fake_client = FakeLLMClient(responses=[statement.model_dump_json()])

    with patch("democracia.generation.pipeline.search", return_value={"c1": [chunk1, chunk2]}):
        res = answer("Pergunta?", candidates=["c1"], client=fake_client)

    assert len(res.sources) == 1
    assert res.sources[0].chunk.chunk_id == "chunk_cited"


def test_answer_reports_discard_reasons() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    chunk_text = "Ampliaremos o atendimento das Unidades Básicas de Saúde para o período noturno."
    retrieved = [_make_retrieved_chunk("chunk_ubs", chunk_text, candidate="c1")]
    retrieved[0].rerank_score = 0.80
    valid_citation = Citation(
        chunk_id="chunk_ubs",
        literal_excerpt="atendimento das Unidades Básicas de Saúde para o período noturno",
    )
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(text="Atendimento noturno nas UBS.", citations=[valid_citation]),
            Statement(text="Atendimento noturno nas UBS.", citations=[valid_citation]),
            Statement(
                text="Contratação de dez mil médicos.",
                citations=[
                    Citation(
                        chunk_id="chunk_ubs",
                        literal_excerpt="contratação imediata de dez mil novos médicos",
                    )
                ],
            ),
        ],
    )
    fake_client = FakeLLMClient(responses=[generated.model_dump_json()])

    with patch("democracia.generation.pipeline.search", return_value={"c1": retrieved}):
        res = answer("Propostas para as UBS?", candidates=["c1"], client=fake_client)

    assert len(res.verified_statements) == 1
    assert res.discard_reasons["unverified_citation"] == 1
    assert res.discard_reasons["duplicate"] == 1
    assert res.discarded_statements_count == 2
