from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import BaseModel

from democracia.comparator.extraction import (
    keyword_hits,
    retrieval_queries,
    retry_context,
    theme_question,
    topic_anchor,
    topic_anchors,
)
from democracia.generation.llm_client import FakeLLMClient
from democracia.generation.pipeline import apply_guardrails, generate_structured_answer
from democracia.generation.prompts import (
    COMPARATOR_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_comparator_messages,
    build_generation_messages,
)
from democracia.generation.verify import (
    enforce_statement_form,
    filter_past_actions,
    filter_topic_drift,
    normalize_statement_form,
)
from democracia.schemas import (
    Chunk,
    Citation,
    ExtractedProposals,
    GeneratedAnswer,
    RetrievedChunk,
    Statement,
)

HOUSING = {
    "id": "housing_sanitation",
    "name": "Habitação e Saneamento",
    "description": "Moradia popular, abastecimento de água, coleta e tratamento de esgoto.",
    "keywords": ["habitação", "moradia", "saneamento", "água", "esgoto", "minha casa minha vida"],
}
CAIADO = {
    "slug": "ronaldo-caiado",
    "name": "Ronaldo Ramos Caiado",
    "ballot_name": "Ronaldo Caiado",
    "party_acronym": "PSD",
    "aliases": ["Caiado", "Governador Caiado"],
}


def _retrieved(chunk_id: str, text: str, score: float | None) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        candidate="ronaldo-caiado",
        party="PSD",
        start_page=48,
        end_page=48,
        section_path="INFRAESTRUTURA > Saneamento",
        chunk_type="list",
        text=text,
        token_count=40,
    )
    return RetrievedChunk(chunk=chunk, rerank_score=score)


def test_retrieval_queries_split_keywords_into_groups() -> None:
    assert retrieval_queries(HOUSING) == [
        "Habitação e Saneamento",
        "Moradia popular, abastecimento de água, coleta e tratamento de esgoto.",
        "habitação moradia saneamento água",
        "esgoto minha casa minha vida",
    ]


def test_retrieval_queries_skip_empty_and_repeated_entries() -> None:
    theme = {"id": "culture_sports", "name": "Cultura", "description": "", "keywords": ["Cultura"]}
    assert retrieval_queries(theme) == ["Cultura"]


def test_theme_question_and_topic_anchor_stay_short() -> None:
    assert theme_question(HOUSING, "Ronaldo Caiado") == (
        "Quais são as propostas de Ronaldo Caiado para Habitação e Saneamento?"
    )
    assert topic_anchor(HOUSING) == (
        "Habitação e Saneamento: habitação, moradia, saneamento, água, esgoto, "
        "minha casa minha vida"
    )
    assert topic_anchors(HOUSING) == [topic_anchor(HOUSING), HOUSING["description"]]
    assert topic_anchors({**HOUSING, "description": ""}) == [topic_anchor(HOUSING)]


def test_keyword_hits_ignore_accents_and_partial_words() -> None:
    text = "Universalização do SANEAMENTO básico e da agua tratada; aguardamos parcerias."
    assert keyword_hits(text, HOUSING["keywords"]) == 2


def test_retry_context_puts_unseen_keyword_chunks_first() -> None:
    pool = [
        _retrieved("shown", "Universalização do saneamento básico em dez anos.", 0.9),
        _retrieved("fiscal", "Adotar estratégia fiscal plurianual com metas de despesa.", 0.4),
        _retrieved("sewage", "Ampliar a coleta de esgoto e o abastecimento de água.", 0.01),
        _retrieved("housing", "Retomar obras de moradia popular paralisadas.", 0.05),
    ]

    context = retry_context(pool, {"shown"}, HOUSING["keywords"], size=2)

    assert [item.chunk.chunk_id for item in context] == ["sewage", "housing"]


def test_comparator_prompt_is_separate_from_the_chat_prompt() -> None:
    chunk = _retrieved("c1", "Universalização do saneamento básico em dez anos.", 0.9)
    question = theme_question(HOUSING, "Ronaldo Caiado")

    comparator = build_comparator_messages(
        question=question,
        theme_name=HOUSING["name"],
        theme_scope=HOUSING["description"],
        retrieved_chunks=[chunk],
        candidate_name="Ronaldo Caiado",
        candidate_party="PSD",
    )
    chat = build_generation_messages(question, [chunk], candidate_name="Ronaldo Caiado")

    assert comparator[0]["content"] == COMPARATOR_SYSTEM_PROMPT
    assert chat[0]["content"] == SYSTEM_PROMPT
    user = comparator[-1]["content"]
    assert "CANDIDATO EM ANÁLISE: Ronaldo Caiado (PSD)" in user
    assert f"PERGUNTA: {question}" in user
    assert f"ITENS DO ESCOPO DO TEMA: {HOUSING['description']}" in user
    assert "propõe, defende, pretende, prevê, se compromete a" in user
    assert "[chunk_id=c1 |" in user


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Ronaldo Caiado propõe universalizar o saneamento básico.",
            "Ronaldo Caiado propõe universalizar o saneamento básico.",
        ),
        (
            "Caiado defende a universalização do saneamento básico.",
            "Ronaldo Caiado defende a universalização do saneamento básico.",
        ),
        (
            "Governador Caiado preve investimentos em coleta de esgoto.",
            "Ronaldo Caiado prevê investimentos em coleta de esgoto.",
        ),
        (
            "Ronaldo Caiado se compromete a ampliar o abastecimento de água.",
            "Ronaldo Caiado se compromete a ampliar o abastecimento de água.",
        ),
        (
            "ronaldo caiado Pretende: retomar obras de moradia popular.",
            "Ronaldo Caiado pretende retomar obras de moradia popular.",
        ),
    ],
)
def test_normalize_statement_form_accepts_neutral_openings(text: str, expected: str) -> None:
    assert normalize_statement_form(text, "Ronaldo Caiado", CAIADO["aliases"]) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Ronaldo Caiado envia ao Congresso o novo marco do saneamento.",
        "Ronaldo Caiado impulsionará a construção de moradias.",
        "O plano propõe universalizar o saneamento básico.",
        "Ronaldo Caiado propõe",
        "Lula propõe universalizar o saneamento básico.",
    ],
)
def test_normalize_statement_form_rejects_other_openings(text: str) -> None:
    assert normalize_statement_form(text, "Ronaldo Caiado", CAIADO["aliases"]) is None


def test_enforce_statement_form_counts_discards() -> None:
    citation = [Citation(chunk_id="c1", literal_excerpt="Universalização do saneamento básico")]
    statements = [
        Statement(text="Caiado propõe universalizar o saneamento.", citations=citation),
        Statement(text="Caiado determina a universalização do saneamento.", citations=citation),
    ]

    kept, discarded = enforce_statement_form(statements, "Ronaldo Caiado", CAIADO["aliases"])

    assert [s.text for s in kept] == ["Ronaldo Caiado propõe universalizar o saneamento."]
    assert discarded == 1


def _cited(*excerpts: str) -> Statement:
    return Statement(
        text="Lula se compromete a manter e expandir o Bolsa Família.",
        citations=[Citation(chunk_id="c1", literal_excerpt=e) for e in excerpts],
    )


def test_filter_past_actions_drops_statements_backed_only_by_past_records() -> None:
    statements = [
        _cited("Recriamos e expandimos o Bolsa Família"),
        _cited("Adotamos uma estratégia fiscal inovadora com o novo arcabouço fiscal"),
        _cited("Recriamos e expandimos o Bolsa Família", "Vamos ampliar o Bolsa Família"),
        _cited("Defendemos a ampliação do Bolsa Família para famílias com crianças"),
        _cited("Manteremos o Bolsa Família e o que construímos até aqui"),
    ]

    kept, discarded = filter_past_actions(statements)

    assert discarded == 2
    assert [s.citations[-1].literal_excerpt for s in kept] == [
        "Vamos ampliar o Bolsa Família",
        "Defendemos a ampliação do Bolsa Família para famílias com crianças",
        "Manteremos o Bolsa Família e o que construímos até aqui",
    ]


class _AxisEmbedder:
    """Embeds sanitation texts on one axis and everything else on the other."""

    def encode_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.array([self._embed(t) for t in texts])

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        return np.array([1.0, 0.0]) if "saneamento" in text.lower() else np.array([0.0, 1.0])


def test_filter_topic_drift_keeps_statements_close_to_any_anchor() -> None:
    statements = [
        Statement(
            text="Ronaldo Caiado propõe universalizar o saneamento.",
            citations=[Citation(chunk_id="c1", literal_excerpt="Universalização do saneamento")],
        )
    ]

    kept, discarded = filter_topic_drift(
        statements, ["Habitação", "Saneamento básico"], _AxisEmbedder(), min_similarity=0.5
    )
    assert (len(kept), discarded) == (1, 0)

    kept, discarded = filter_topic_drift(
        statements, ["Habitação", "Moradia popular"], _AxisEmbedder(), min_similarity=0.5
    )
    assert (len(kept), discarded) == (0, 1)


class _ExcerptFaithfulEmbedder:
    def encode_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0])

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.array([[0.35, float(np.sqrt(1 - 0.35**2))]] * len(texts))


@pytest.mark.parametrize(("excerpt_support", "kept_count"), [(True, 1), (False, 0)])
def test_filter_topic_drift_excerpt_margin_can_be_disabled(
    excerpt_support: bool, kept_count: int
) -> None:
    statement = Statement(
        text="Pablo Marçal defende regularização fundiária de territórios reconhecidos.",
        citations=[
            Citation(chunk_id="c1", literal_excerpt="Regularização fundiária de territórios")
        ],
    )

    kept, _ = filter_topic_drift(
        [statement],
        "Cultura e Esporte: cultura, arte, esporte",
        _ExcerptFaithfulEmbedder(),
        min_similarity=0.40,
        excerpt_support=excerpt_support,
    )

    assert len(kept) == kept_count


def test_generate_structured_answer_reports_each_outcome() -> None:
    statement = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Ronaldo Caiado propõe universalizar o saneamento.",
                citations=[
                    Citation(chunk_id="c1", literal_excerpt="Universalização do saneamento")
                ],
            )
        ],
    ).model_dump_json()
    no_base = json.dumps({"no_base": True, "statements": []})
    messages = [{"role": "user", "content": "contexto"}]

    assert generate_structured_answer(FakeLLMClient([statement]), messages, "c")[0] == "statements"
    assert generate_structured_answer(FakeLLMClient([no_base]), messages, "c")[0] == "no_base"
    invalid = FakeLLMClient(["{sem json", "nem aqui"])
    assert generate_structured_answer(invalid, messages, "c") == ("invalid", None)
    assert len(invalid.calls) == 2


class _SchemaRecordingClient(FakeLLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses)
        self.schemas: list[object] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.schemas.append(schema)
        return super().generate(messages, schema, temperature)


def test_comparator_schema_asks_for_statements_before_no_base() -> None:
    assert list(ExtractedProposals.model_json_schema()["properties"]) == ["statements", "no_base"]
    raw = json.dumps(
        {
            "statements": [
                {
                    "text": "Ronaldo Caiado propõe universalizar o saneamento.",
                    "citations": [
                        {"chunk_id": "c1", "literal_excerpt": "Universalização do saneamento"}
                    ],
                }
            ],
            "no_base": False,
        }
    )
    client = _SchemaRecordingClient([raw])

    outcome, parsed = generate_structured_answer(
        client, [{"role": "user", "content": "contexto"}], "c", schema=ExtractedProposals
    )

    assert client.schemas == [ExtractedProposals]
    assert outcome == "statements"
    assert isinstance(parsed, GeneratedAnswer)
    assert parsed.statements[0].citations[0].chunk_id == "c1"


def test_apply_guardrails_uses_the_given_anchor_and_threshold() -> None:
    chunk = _retrieved("c1", "Universalização do saneamento básico em dez anos.", 0.9)
    parsed = GeneratedAnswer(
        no_base=False,
        statements=[
            Statement(
                text="Ronaldo Caiado propõe universalizar o saneamento básico.",
                citations=[
                    Citation(chunk_id="c1", literal_excerpt="Universalização do saneamento básico")
                ],
            ),
            Statement(
                text="Ronaldo Caiado propõe universalizar o saneamento em 5 anos.",
                citations=[
                    Citation(chunk_id="c1", literal_excerpt="Universalização do saneamento básico")
                ],
            ),
        ],
    )

    kept, discards = apply_guardrails(
        parsed,
        [chunk],
        "ronaldo-caiado",
        "Habitação e Saneamento: saneamento, esgoto",
        _AxisEmbedder(),
        [CAIADO],
        topic_drift_threshold=0.5,
    )

    assert [s.text for s in kept] == ["Ronaldo Caiado propõe universalizar o saneamento básico."]
    assert kept[0].candidate == "ronaldo-caiado"
    assert +discards == {"unsupported_number": 1}
