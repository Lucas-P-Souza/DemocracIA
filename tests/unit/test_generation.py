import json

import pytest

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


def test_verify_answer_rejects_misspelled_excerpt() -> None:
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

    assert verified == []
    assert discarded_count == 1


def test_verify_answer_ignores_markup_and_returns_source_span() -> None:
    chunk_text = (
        "Criaremos o **Programa Escola nas Férias** , oferecendo esporte, arte, música "
        "e literatura nas escolas públicas."
    )
    retrieved = [_make_retrieved_chunk("chunk_edu_02", chunk_text, theme="educacao")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Programa de férias com esporte e cultura nas escolas.",
                citations=[
                    Citation(
                        chunk_id="chunk_edu_02",
                        literal_excerpt="programa escola nas ferias, oferecendo esporte, arte",
                    )
                ],
            )
        ],
    )

    verified, _ = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert verified[0].citations[0].literal_excerpt == (
        "Programa Escola nas Férias , oferecendo esporte, arte"
    )


def test_verify_answer_rejects_flipped_verb() -> None:
    chunk_text = (
        "Com o objetivo de reduzir efetivamente a carga tributária sobre a produção "
        "e o consumo das famílias."
    )
    retrieved = [_make_retrieved_chunk("chunk_fiscal_01", chunk_text, theme="tributos")]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Aumento da carga tributária sobre a produção.",
                citations=[
                    Citation(
                        chunk_id="chunk_fiscal_01",
                        literal_excerpt="objetivo de aumentar efetivamente a carga tributária",
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert verified == []
    assert discarded_count == 1


def test_verify_answer_rejects_excerpt_extending_chunk() -> None:
    chunk_text = "Ampliar o acesso à atenção primária em todas as regiões."
    retrieved = [_make_retrieved_chunk("chunk_saude_03", chunk_text)]
    generated = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Privatização integral do SUS.",
                citations=[
                    Citation(
                        chunk_id="chunk_saude_03",
                        literal_excerpt=chunk_text + " e privatizar integralmente o SUS",
                    )
                ],
            )
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert verified == []
    assert discarded_count == 1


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
        verified[0].citations[0].literal_excerpt == "Implantação de prontuário eletrônico unificado"
    )


class _ScriptedOllama:
    def __init__(self, errors: list[Exception], **kwargs: object) -> None:
        self.kwargs = kwargs
        self.errors = errors
        self.calls = 0

    def chat(self, **kwargs: object) -> object:
        self.calls += 1
        raise self.errors.pop(0)


def _patch_ollama(
    monkeypatch: pytest.MonkeyPatch, errors: list[Exception]
) -> list[_ScriptedOllama]:
    from democracia.generation import llm_client

    created: list[_ScriptedOllama] = []

    def factory(**kwargs: object) -> _ScriptedOllama:
        created.append(_ScriptedOllama(list(errors), **kwargs))
        return created[-1]

    monkeypatch.setattr(llm_client.ollama, "Client", factory)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _seconds: None)
    return created


def test_ollama_client_passes_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from democracia.generation.llm_client import OllamaClient
    from democracia.settings import settings

    created = _patch_ollama(monkeypatch, [])
    OllamaClient(model="qwen2.5:3b-instruct")
    OllamaClient(model="qwen2.5:3b-instruct", timeout=30.0)

    assert created[0].kwargs["timeout"] == settings.ollama_timeout_seconds
    assert created[1].kwargs["timeout"] == 30.0


def test_ollama_client_reports_missing_model_without_retrying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ollama

    from democracia.generation.llm_client import LLMModelNotFoundError, OllamaClient

    created = _patch_ollama(
        monkeypatch, [ollama.ResponseError("model 'qwen2.5:3b-instruct' not found", 404)]
    )
    client = OllamaClient(model="qwen2.5:3b-instruct")

    with pytest.raises(LLMModelNotFoundError) as excinfo:
        client.generate([{"role": "user", "content": "Quais as propostas para o SUS?"}])

    assert excinfo.value.model == "qwen2.5:3b-instruct"
    assert created[0].calls == 1


def test_ollama_client_reports_unreachable_server_after_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from democracia.generation.llm_client import (
        LLMModelNotFoundError,
        LLMUnavailableError,
        OllamaClient,
    )

    refused = ConnectionError("Failed to connect to Ollama")
    created = _patch_ollama(monkeypatch, [refused, refused])
    client = OllamaClient(model="qwen2.5:3b-instruct")

    with pytest.raises(LLMUnavailableError) as excinfo:
        client.generate([{"role": "user", "content": "Quais as propostas para o SUS?"}])

    assert not isinstance(excinfo.value, LLMModelNotFoundError)
    assert created[0].calls == 2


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
    fake_retrieved[0].rerank_score = 0.01

    with patch("democracia.generation.pipeline.search", return_value={"lula": fake_retrieved}):
        result = answer("Qual a proposta sobre saneamento?", candidates=["lula"])

    assert result.abstain is True
    assert "não aborda o tema" in (result.abstain_reason or "")
    assert result.verified_statements == []


def test_answer_pipeline_abstains_when_rerank_score_is_missing() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    unscored = [_make_retrieved_chunk("chunk_1", "Texto sobre saneamento básico")]
    unscored[0].rerank_score = None

    with patch("democracia.generation.pipeline.search", return_value={"lula": unscored}):
        result = answer("Qual a proposta sobre saneamento?", candidates=["lula"])

    assert result.abstain is True
    assert result.abstain_code == "below_relevance_gate"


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
    from democracia.generation.prompts import SYSTEM_PROMPT, build_generation_messages

    assert "NUNCA gere afirmações genéricas" in SYSTEM_PROMPT
    assert "letra por letra" in SYSTEM_PROMPT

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

        detected_ordered = _detect_mentioned_candidates(
            "O que Tarcísio e Flávio propõem?",
            available_candidates=["flavio-bolsonaro", "lula", "tarcisio-de-freitas"],
        )
        assert detected_ordered == ["flavio-bolsonaro", "tarcisio-de-freitas"]

        detected_none = _detect_mentioned_candidates(
            "Quais as propostas gerais para saúde?",
            available_candidates=["lula", "tarcisio-de-freitas"],
        )
        assert detected_none == []


def test_resolve_candidates_orders_by_ballot_name() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import _resolve_candidates

    fake_metadata = [
        {"slug": "lula", "ballot_name": "Lula"},
        {"slug": "flavio-bolsonaro", "ballot_name": "Flávio Bolsonaro"},
        {"slug": "zema", "ballot_name": "Romeu Zema"},
        {"slug": "augusto-cury", "ballot_name": "Escritor Augusto Cury"},
    ]

    with patch(
        "democracia.generation.pipeline._load_candidates_metadata", return_value=fake_metadata
    ):
        assert _resolve_candidates(None) == ["augusto-cury", "flavio-bolsonaro", "lula", "zema"]
        assert _resolve_candidates(["zema", "lula", "flavio-bolsonaro"]) == [
            "flavio-bolsonaro",
            "lula",
            "zema",
        ]


def test_answer_processes_all_eligible_candidates() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    health_excerpt = "Ampliar a atenção primária à saúde com novas UBS"
    health_text = f"{health_excerpt} nos municípios da região metropolitana."

    def _make_candidate_chunk(cand: str, score: float) -> list[RetrievedChunk]:
        c = _make_retrieved_chunk(f"chk_{cand}", health_text, candidate=cand)
        c.rerank_score = score
        return [c]

    search_return = {
        "silva-2026": _make_candidate_chunk("silva-2026", 0.95),
        "oliveira-2026": _make_candidate_chunk("oliveira-2026", 0.90),
        "santos-2026": _make_candidate_chunk("santos-2026", 0.85),
    }

    health_statement = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Ampliação da atenção primária à saúde com novas UBS.",
                citations=[
                    Citation(
                        chunk_id="chk_silva-2026",
                        literal_excerpt=health_excerpt,
                    )
                ],
            )
        ],
    )
    fake_client = FakeLLMClient(responses=[health_statement.model_dump_json()] * 3)

    with patch("democracia.generation.pipeline.search", return_value=search_return):
        result = answer(
            "Quais as propostas para saúde?",
            candidates=["silva-2026", "oliveira-2026", "santos-2026"],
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

    assert "Família: Programa Família; Educação: Alfabetização no 2o ano" in unpacked
    assert "Família: Apoio a pais; Educação: Escola em tempo integral" in unpacked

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


def test_verify_answer_matches_table_row_but_not_mixed_rows() -> None:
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
                text="Apoio a pais combinado com escola em tempo integral.",
                citations=[
                    Citation(
                        chunk_id="chunk_tbl_01",
                        literal_excerpt="Família: Apoio a pais; Educação: Escola em tempo integral",
                    )
                ],
            ),
            Statement(
                text="Alfabetização junto com escola integral.",
                citations=[
                    Citation(
                        chunk_id="chunk_tbl_01",
                        literal_excerpt="Alfabetização no 2o ano Escola em tempo integral",
                    )
                ],
            ),
        ],
    )

    verified, discarded_count = verify_answer(generated, retrieved)

    assert len(verified) == 1
    assert verified[0].text.startswith("Apoio a pais")
    assert discarded_count == 1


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


def test_filter_unsupported_numbers() -> None:
    from democracia.generation.verify import filter_unsupported_numbers

    chunk_text = "Elevar o investimento em saneamento para 1,5% do PIB e construir vinte estações."
    retrieved = [_make_retrieved_chunk("chunk_san_01", chunk_text, theme="saneamento")]
    citation = Citation(chunk_id="chunk_san_01", literal_excerpt="investimento em saneamento")
    statements = [
        Statement(text="Investimento de 1,5% do PIB em saneamento.", citations=[citation]),
        Statement(text="Construção de 20 estações de tratamento.", citations=[citation]),
        Statement(text="Investimento de 1,17% do PIB em saneamento.", citations=[citation]),
    ]

    kept, discarded = filter_unsupported_numbers(statements, retrieved)

    assert [s.text for s in kept] == [
        "Investimento de 1,5% do PIB em saneamento.",
        "Construção de 20 estações de tratamento.",
    ]
    assert discarded == 1


def _single_citation_answer(
    chunk_id: str, excerpt: str, text: str = "Afirmação."
) -> GeneratedAnswer:
    return GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(text=text, citations=[Citation(chunk_id=chunk_id, literal_excerpt=excerpt)])
        ],
    )


def test_verify_answer_rejects_excerpt_cut_inside_a_word() -> None:
    chunk_text = "Defendemos a desmilitarização da segurança pública e a meta de 1,57% do PIB."
    retrieved = [_make_retrieved_chunk("chunk_seg_01", chunk_text, theme="seguranca")]

    prefix_cut = _single_citation_answer("chunk_seg_01", "militarização da segurança pública")
    number_cut = _single_citation_answer("chunk_seg_01", "segurança pública e a meta de 1,5")

    assert verify_answer(prefix_cut, retrieved) == ([], 1)
    assert verify_answer(number_cut, retrieved) == ([], 1)


def test_verify_answer_rejects_excerpt_joining_table_rows() -> None:
    raw_table = (
        "|Medida|Posição|\n|---|---|\n|Aumentar impostos|Rejeita|\n|Reduzir gastos públicos|Apoia|"
    )
    retrieved = [_make_retrieved_chunk("chunk_tbl_02", raw_table, theme="tributos")]

    cross_row = _single_citation_answer("chunk_tbl_02", "Rejeita reduzir gastos públicos")
    same_row = _single_citation_answer(
        "chunk_tbl_02", "Medida: Reduzir gastos públicos; Posição: Apoia"
    )

    assert verify_answer(cross_row, retrieved) == ([], 1)
    verified, _ = verify_answer(same_row, retrieved)
    assert len(verified) == 1


def test_verify_answer_accepts_superscript_ordinals_and_list_items() -> None:
    chunk_text = (
        "O Brasil ocupa a 3<sup>a</sup> posição no ranking.\n"
        "- Ampliar creches\n- Reformar escolas\n"
        "- Combater o desmatamento\n- Ilegal ocupação de terras será punida"
    )
    retrieved = [_make_retrieved_chunk("chunk_edu_03", chunk_text, theme="educacao")]

    def accepted(excerpt: str) -> bool:
        return bool(verify_answer(_single_citation_answer("chunk_edu_03", excerpt), retrieved)[0])

    assert accepted("O Brasil ocupa a 3ª posição no ranking")
    assert accepted("Ampliar creches - Reformar escolas")
    assert accepted("- Ampliar creches • Reformar escolas")
    assert not accepted("Ampliar creches Reformar escolas")
    assert not accepted("Combater o desmatamento ilegal ocupação de terras")


def test_filter_unsupported_numbers_distinguishes_decimals_and_scales() -> None:
    from democracia.generation.verify import filter_unsupported_numbers

    chunk_text = (
        "Destinar 1,5% do PIB ao saneamento, criar 10 mil vagas, construir vinte "
        "estações e pagar R$ 1,50 por litro."
    )
    retrieved = [_make_retrieved_chunk("chunk_san_02", chunk_text, theme="saneamento")]
    citation = Citation(chunk_id="chunk_san_02", literal_excerpt="Destinar 1,5% do PIB")

    def kept(text: str) -> bool:
        statement = Statement(text=text, citations=[citation])
        return bool(filter_unsupported_numbers([statement], retrieved)[0])

    assert kept("Destinar 1,5% do PIB ao saneamento.")
    assert kept("Criar 10.000 vagas.")
    assert kept("Criar 10 mil vagas.")
    assert not kept("Criar 10 vagas.")
    assert kept("Criar dez mil vagas.")
    assert kept("Construir 20 estações.")
    assert not kept("Destinar 15% do PIB ao saneamento.")
    assert not kept("Criar 1000 vagas.")
    assert not kept("Construir trinta estações.")
    assert not kept("Pagar R$ 150 por litro.")


def test_verify_answer_rejects_hyphen_prefix_cut_pipe_and_headerless_mixing() -> None:
    prose = "Defendemos a não-intervenção militar em países vizinhos da América do Sul."
    headerless = "|Aumentar impostos|Rejeitamos|\n|Reduzir gastos públicos|Apoiamos|"
    retrieved = [
        _make_retrieved_chunk("chunk_ext_01", prose, theme="externa"),
        _make_retrieved_chunk("chunk_tbl_03", headerless, theme="tributos"),
    ]

    def accepted(chunk_id: str, excerpt: str) -> bool:
        return bool(verify_answer(_single_citation_answer(chunk_id, excerpt), retrieved)[0])

    assert not accepted("chunk_ext_01", "intervenção militar em países vizinhos")
    assert accepted("chunk_ext_01", "não-intervenção militar em países vizinhos")
    assert not accepted("chunk_tbl_03", "Rejeitamos| |Reduzir gastos públicos")
    assert not accepted("chunk_tbl_03", "Aumentar impostos: Reduzir gastos públicos")
    assert accepted("chunk_tbl_03", "Reduzir gastos públicos; Apoiamos")


def test_filter_unsupported_numbers_checks_numbered_identifiers() -> None:
    from democracia.generation.verify import filter_unsupported_numbers

    chunk_text = "Duplicar a BR-163, acabar com a escala 6x1 e reforçar a vigilância da Covid."
    retrieved = [_make_retrieved_chunk("chunk_inf_01", chunk_text, theme="infraestrutura")]
    citation = Citation(chunk_id="chunk_inf_01", literal_excerpt="Duplicar a BR-163")

    def kept(text: str) -> bool:
        statement = Statement(text=text, citations=[citation])
        return bool(filter_unsupported_numbers([statement], retrieved)[0])

    assert kept("Duplicação da BR-163.")
    assert kept("Fim da escala 6x1.")
    assert kept("Vigilância da COVID-19.")
    assert not kept("Duplicação da BR-364.")
    assert not kept("Fim da escala 6x2.")


def test_answer_reports_abstain_codes() -> None:
    from unittest.mock import patch

    from democracia.generation.pipeline import answer

    relevant = [_make_retrieved_chunk("chunk_x", "Ampliar o programa de saneamento básico.", "c1")]
    weak = [_make_retrieved_chunk("chunk_y", "Texto institucional sem proposta.", "c1")]
    weak[0].rerank_score = 0.001

    def run(chunks: list[RetrievedChunk], responses: list[str]) -> str | None:
        with patch("democracia.generation.pipeline.search", return_value={"c1": chunks}):
            result = answer("Saneamento?", candidates=["c1"], client=FakeLLMClient(responses))
        return result.abstain_code

    no_base = json.dumps({"no_base": True, "statements": []})
    assert run(weak, []) == "below_relevance_gate"
    assert run(relevant, [no_base]) == "model_found_no_basis"
    assert run(relevant, ["not json", "still not json"]) == "invalid_model_output"


def test_rewrite_query_without_history_returns_question() -> None:
    from democracia.generation.query_rewrite import rewrite_query

    client = FakeLLMClient(responses=["Quais as propostas para segurança pública?"])
    query = "Quais as propostas para segurança pública?"
    assert rewrite_query(query, history=[], client=client) == query
    assert client.calls == []


def test_rewrite_query_uses_history() -> None:
    from democracia.generation.query_rewrite import rewrite_query

    client = FakeLLMClient(
        responses=['"Quais as propostas de Romeu Zema para a segurança pública?"']
    )
    history = [
        {"role": "user", "content": "O que Lula propõe para a segurança pública?"},
        {"role": "assistant", "content": "Lula: Criação do Ministério da Segurança Pública."},
    ]
    result = rewrite_query("E o Zema?", history=history, client=client)

    assert result == "Quais as propostas de Romeu Zema para a segurança pública?"
    assert len(client.calls) == 1
    assert "Criação do Ministério da Segurança Pública" in client.calls[0][0]["content"]


def test_rewrite_query_propagates_unavailable_llm() -> None:
    from democracia.generation.llm_client import LLMUnavailableError
    from democracia.generation.query_rewrite import rewrite_query

    class FailingClient:
        def generate(self, *args: object, **kwargs: object) -> str:
            raise LLMUnavailableError("Ollama generation failed")

    history = [{"role": "user", "content": "O que os planos dizem sobre o SUS?"}]
    with pytest.raises(LLMUnavailableError):
        rewrite_query("E sobre vacinação?", history=history, client=FailingClient())


def test_rewrite_query_rejects_invalid_outputs() -> None:
    from democracia.generation.query_rewrite import rewrite_query

    history = [
        {"role": "user", "content": "Quais as propostas para o ensino fundamental?"},
        {"role": "assistant", "content": "Lula: Ampliação da educação em tempo integral."},
    ]
    invalid_outputs = [
        "",
        "   ",
        '{"question": "Quais as propostas de Lula para o ensino médio?"}',
        "Quais as propostas de Lula para o ensino médio? " * 10,
        "Claro! Aqui está a pergunta reescrita para a busca",
        "Quais as propostas?\nObservação: considerei o histórico.",
    ]
    for output in invalid_outputs:
        client = FakeLLMClient(responses=[output])
        result = rewrite_query("E para o ensino médio?", history=history, client=client)
        assert result == "E para o ensino médio?", output


def test_rewrite_query_ignores_empty_history_entries() -> None:
    from democracia.generation.query_rewrite import rewrite_query

    client = FakeLLMClient(responses=["Quais as propostas para o saneamento básico?"])
    history = [{"role": "assistant", "content": ""}]
    assert rewrite_query("E o saneamento?", history=history, client=client) == "E o saneamento?"
    assert client.calls == []


def _budget_search_results() -> dict[str, list[RetrievedChunk]]:
    return {
        cand: [
            _make_retrieved_chunk(
                f"chk_{cand}",
                "Ampliaremos a rede de creches públicas em tempo integral nas capitais.",
                candidate=cand,
            )
        ]
        for cand in ("rede-a", "rede-b")
    }


def _creche_answer(cand: str) -> str:
    return GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Ampliação da rede de creches públicas em tempo integral.",
                citations=[
                    Citation(
                        chunk_id=f"chk_{cand}",
                        literal_excerpt="Ampliaremos a rede de creches públicas em tempo integral",
                    )
                ],
            )
        ],
    ).model_dump_json()


def test_answer_skips_remaining_candidates_once_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    from democracia.generation import pipeline

    clock = {"now": 0.0}
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: clock["now"])

    class SlowClient(FakeLLMClient):
        def generate(self, messages, schema=None, temperature=0.0):  # type: ignore[no-untyped-def]
            clock["now"] += 100.0
            return super().generate(messages, schema, temperature)

    client = SlowClient(responses=[_creche_answer("rede-a"), _creche_answer("rede-b")])
    with patch.object(pipeline, "search", return_value=_budget_search_results()):
        result = pipeline.answer(
            "Quais as propostas para creches?",
            candidates=["rede-a", "rede-b"],
            client=client,
            deadline=50.0,
        )

    assert len(client.calls) == 1
    assert result.abstain is False
    assert [s.candidate for s in result.verified_statements] == ["rede-a"]
    assert result.skipped_candidates == ["rede-b"]


def test_answer_abstains_when_budget_is_spent_before_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    from democracia.generation import pipeline

    monkeypatch.setattr(pipeline.time, "monotonic", lambda: 200.0)
    client = FakeLLMClient(responses=[_creche_answer("rede-a")])
    with patch.object(pipeline, "search", return_value=_budget_search_results()):
        result = pipeline.answer(
            "Quais as propostas para creches?",
            candidates=["rede-a", "rede-b"],
            client=client,
            deadline=100.0,
        )

    assert client.calls == []
    assert result.abstain is True
    assert result.abstain_code == "time_budget_exceeded"
    assert result.skipped_candidates == ["rede-a", "rede-b"]
    assert "tempo limite" in (result.abstain_reason or "")
