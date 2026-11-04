import logging

from democracia.generation.llm_client import LLMClient
from democracia.schemas import Answer

logger = logging.getLogger(__name__)


def format_answer_markdown(answer: Answer) -> str:
    """Format an Answer object into user-facing Markdown with citation badges."""
    if answer.abstain:
        reason = (
            answer.abstain_reason
            or "O plano de governo não aborda este tema com relevância suficiente."
        )
        msg = f"**Abstenção:** {reason}"
        if answer.discarded_statements_count > 0:
            msg += (
                f"\n\n*(Nota: {answer.discarded_statements_count} afirmação(ões) gerada(s) "
                "foram descartadas pelos guardrails por ausência de citação literal comprovada.)*"
            )
        return msg

    lines: list[str] = []
    chunk_index_map: dict[str, int] = {}
    current_index = 1

    for stmt in answer.verified_statements:
        badge_tags: list[str] = []
        for cit in stmt.citations:
            if cit.chunk_id not in chunk_index_map:
                chunk_index_map[cit.chunk_id] = current_index
                current_index += 1
            badge_tags.append(f"[{chunk_index_map[cit.chunk_id]}]")

        badges_str = "".join(badge_tags)
        lines.append(f"• {stmt.text} {badges_str}".strip())

    if answer.discarded_statements_count > 0:
        lines.append(
            f"\n\n*(Nota: {answer.discarded_statements_count} afirmação(ões) sem citação "
            "comprovada foram descartadas pelos guardrails.)*"
        )

    return "\n\n".join(lines)


REWRITE_PROMPT = (
    "Você é um assistente que reescreve perguntas de acompanhamento em uma conversa "
    "eleitoral para torná-las consultas de busca autônomas e autocontidas.\n\n"
    "HISTÓRICO DA CONVERSA:\n"
    "{history_str}\n\n"
    "NOVA PERGUNTA:\n"
    "{question}\n\n"
    "INSTRUÇÕES:\n"
    "- Reescreva a nova pergunta substituindo pronomes e referências implícitas "
    "pelos nomes reais dos candidatos ou temas discutidos no histórico.\n"
    "- Formule uma pergunta de busca objetiva e direta sobre as propostas oficiais do candidato.\n"
    "- Nunca copie mensagens de erro ou justificativas de abstenção anteriores na nova consulta.\n"
    "- Mantenha a pergunta em português, concisa, neutra e sem adicionar informações externas.\n"
    "- Responda APENAS com a pergunta reescrita, sem explicações ou introduções."
)


def rewrite_query(
    question: str,
    history: list[dict[str, str]],
    client: LLMClient | None = None,
) -> str:
    """Rewrite a follow-up query into a standalone question using conversation history."""
    if not history:
        return question.strip()

    history_parts: list[str] = []
    for msg in history[-4:]:
        role = "Usuário" if msg.get("role") == "user" else "Assistente"
        content = msg.get("content", "").strip()
        history_parts.append(f"{role}: {content}")
    history_str = "\n".join(history_parts)

    prompt = REWRITE_PROMPT.format(history_str=history_str, question=question.strip())

    if client is not None:
        try:
            response = client.generate([{"role": "user", "content": prompt}], temperature=0.0)
            rewritten = response.strip().replace('"', "")
            if rewritten and len(rewritten) > 5:
                return rewritten
        except Exception as exc:
            logger.warning("Query rewrite failed, falling back to original query: %s", exc)

    return question.strip()
