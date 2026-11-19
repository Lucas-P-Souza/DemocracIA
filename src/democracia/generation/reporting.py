from __future__ import annotations

from collections.abc import Sequence

from democracia.generation.llm_client import LLMModelNotFoundError, LLMUnavailableError
from democracia.schemas import Answer, DiscardReason

DISCARD_REASON_LABELS: dict[DiscardReason, str] = {
    "unverified_citation": "citação não encontrada literalmente no plano",
    "unsupported_number": "número ausente do trecho citado",
    "unsupported_statement": "afirmação não sustentada pelo trecho citado",
    "topic_drift": "fora do tema da pergunta",
    "cross_attribution": "atribuída a outro candidato",
    "duplicate": "repetida",
    "statement_form": "fora do formato neutro de proposta",
    "past_action": "ação já realizada, não proposta",
}


def describe_discards(answer: Answer) -> str:
    """PT-BR sentence listing why generated statements were dropped; empty when none were."""
    count = answer.discarded_statements_count
    if count <= 0:
        return ""
    reasons = [
        f"{n} {DISCARD_REASON_LABELS[reason]}"
        for reason, n in answer.discard_reasons.items()
        if n > 0 and reason in DISCARD_REASON_LABELS
    ]
    detail = (
        "; ".join(reasons)
        if reasons
        else "citação não encontrada no texto, número ou afirmação sem respaldo, fuga do "
        "tema, atribuição a outro candidato ou repetição"
    )
    return (
        f"{count} afirmação(ões) gerada(s) pelo modelo foram descartadas na "
        f"verificação automática: {detail}."
    )


def describe_skipped_candidates(names: Sequence[str]) -> str:
    if not names:
        return ""
    return (
        "O tempo limite da consulta foi atingido antes de gerar respostas para: "
        f"{', '.join(names)}. Selecione menos candidatos para obter uma resposta completa."
    )


def describe_llm_error(error: LLMUnavailableError) -> str:
    if isinstance(error, LLMModelNotFoundError):
        return (
            f"O modelo de linguagem '{error.model}' não está instalado no Ollama. "
            f"Execute `ollama pull {error.model}` e tente novamente."
        )
    return (
        "O modelo de linguagem não respondeu. Verifique se o Ollama está em execução "
        "e tente novamente."
    )
