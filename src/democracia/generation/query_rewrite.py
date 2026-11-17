from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence

from democracia.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

MAX_REWRITE_CHARS = 300
HISTORY_WINDOW = 4
HISTORY_ENTRY_CHARS = 600

REWRITE_PROMPT = (
    "Você reescreve perguntas de usuários de uma ferramenta de consulta a planos de governo.\n"
    "Produza uma pergunta de busca autônoma e autocontida a partir do histórico e da nova "
    "pergunta.\n\n"
    "HISTÓRICO DA CONVERSA:\n"
    "{history_str}\n\n"
    "NOVA PERGUNTA:\n"
    "{question}\n\n"
    "DIRETRIZES:\n"
    "1. PERGUNTAS ABRANGENTES OU COMPARATIVAS: se a nova pergunta mencionar 'quais candidatos', "
    "'todos', 'quem', 'compare' ou for independente do histórico, não a restrinja ao candidato "
    "citado antes. Exemplo: 'Quais candidatos propõem ampliar o saneamento básico?'.\n"
    "2. CONTINUAÇÃO COM PRONOMES OU ELIPSE: se a nova pergunta depender do histórico "
    "(ex: 'e sobre saúde?', 'o que ele propõe a respeito?'), substitua o pronome pelo nome do "
    "candidato em foco no histórico e mantenha o tema anterior quando ele estiver implícito.\n"
    "3. TROCA DE CANDIDATO: se a nova pergunta mantiver o tema e mudar de candidato "
    "(ex: 'e o candidato <NOME>?'), formule a pergunta para o novo candidato com o tema "
    "anterior.\n"
    "4. Não inclua mensagens de erro, abstenções, citações ou metadados.\n"
    "5. Não acrescente informações que não estejam no histórico ou na nova pergunta.\n"
    "6. Responda APENAS com uma única pergunta em português terminada em '?', sem introduções, "
    "aspas ou formatação."
)

_INTERROGATIVE_PREFIX = re.compile(
    r"^(qual|quais|o que|que|como|quem|quando|onde|por que|porque|quanto|quantos|quantas|"
    r"existe|existem|há|ha|algum|alguma)\b",
    re.IGNORECASE,
)
_QUOTE_CHARS = "\"'“”‘’«»`"


def _format_history(history: Sequence[Mapping[str, str]]) -> str:
    lines: list[str] = []
    for entry in history[-HISTORY_WINDOW:]:
        role = "Usuário" if entry.get("role") == "user" else "Assistente"
        content = " ".join(entry.get("content", "").split())[:HISTORY_ENTRY_CHARS]
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def is_valid_rewrite(text: str) -> bool:
    """Accept only a single-line, question-like search query of bounded length."""
    if not text or len(text) > MAX_REWRITE_CHARS or "\n" in text:
        return False
    if text[0] in "{[" or text.endswith(("}", "]")):
        return False
    if len(text.split()) < 3:
        return False
    return text.endswith("?") or bool(_INTERROGATIVE_PREFIX.match(text))


def rewrite_query(
    question: str,
    history: Sequence[Mapping[str, str]],
    client: LLMClient | None = None,
) -> str:
    """Rewrite a follow-up into a standalone question; falls back to the original question."""
    original = question.strip()
    history_str = _format_history(history)
    if not history_str or client is None:
        return original

    prompt = REWRITE_PROMPT.format(history_str=history_str, question=original)
    try:
        response = client.generate([{"role": "user", "content": prompt}], temperature=0.0)
    except RuntimeError as exc:
        logger.warning("Query rewrite failed, using the original question: %s", exc)
        return original

    rewritten = response.strip().strip(_QUOTE_CHARS).strip()
    if not is_valid_rewrite(rewritten):
        logger.info("Discarding query rewrite output: %r", response[:MAX_REWRITE_CHARS])
        return original
    return rewritten
