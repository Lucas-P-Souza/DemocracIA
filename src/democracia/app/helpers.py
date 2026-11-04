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

    chunk_candidate_map: dict[str, str] = {
        s.chunk.chunk_id: s.chunk.candidate for s in answer.sources
    }
    chunk_index_map: dict[str, int] = {}
    current_index = 1

    candidate_display: dict[str, str] = {}
    from democracia.settings import settings

    config_path = settings.data_dir.parent / "config" / "candidates.yaml"
    if config_path.exists():
        import yaml

        with open(config_path, encoding="utf-8") as f:
            cdata = yaml.safe_load(f) or {}
            for c in cdata.get("candidates", []):
                candidate_display[c["slug"]] = (
                    f"{c.get('ballot_name', c.get('name'))} ({c.get('party_acronym')})"
                )

    statement_candidates: list[str | None] = []
    for stmt in answer.verified_statements:
        cand: str | None = None
        for cit in stmt.citations:
            cand = chunk_candidate_map.get(cit.chunk_id)
            if cand:
                break
        statement_candidates.append(cand)

    distinct_candidates = list(dict.fromkeys(c for c in statement_candidates if c is not None))

    lines: list[str] = []
    if len(distinct_candidates) > 1:
        for cand in distinct_candidates:
            display_title = candidate_display.get(cand, cand.upper())
            lines.append(f"### {display_title}")
            for stmt, c_cand in zip(answer.verified_statements, statement_candidates, strict=False):
                if c_cand != cand:
                    continue
                badge_tags: list[str] = []
                for cit in stmt.citations:
                    if cit.chunk_id not in chunk_index_map:
                        chunk_index_map[cit.chunk_id] = current_index
                        current_index += 1
                    badge_tags.append(f"[{chunk_index_map[cit.chunk_id]}]")
                badges_str = "".join(badge_tags)
                lines.append(f"• {stmt.text} {badges_str}".strip())
    else:
        for stmt in answer.verified_statements:
            badge_tags = []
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

    return "\n\n".join(lines).strip()


REWRITE_PROMPT = (
    "Você é um assistente especializado em processar consultas de usuários "
    "em uma plataforma eleitoral.\n"
    "Seu objetivo é produzir uma consulta de busca autônoma e autocontida a partir do "
    "histórico e da nova pergunta.\n\n"
    "HISTÓRICO DA CONVERSA:\n"
    "{history_str}\n\n"
    "NOVA PERGUNTA:\n"
    "{question}\n\n"
    "DIRETRIZES:\n"
    "1. PERGUNTAS ABRANGENTES OU COMPARATIVAS: Se a nova pergunta mencionar termos como "
    "'quais candidatos', 'todos', 'quem', 'compare', ou formular uma pergunta nova e "
    "independente sem pronomes que se refiram ao candidato do histórico, NÃO restrinja a busca "
    "ao candidato anterior. Mantenha a pergunta aberta a todos os candidatos "
    "(ex: 'Quais as propostas dos candidatos sobre o combate ao crime organizado?').\n"
    "2. CONTINUAÇÃO DE TÓPICO COM PRONOMES: Se a nova pergunta contiver pronomes ou for uma "
    "continuação elíptica (ex: 'e sobre saúde?', 'o que ele propõe a respeito?'), "
    "substitua o pronome pelo nome do candidato em foco no histórico recente.\n"
    "3. TROCA DE CANDIDATO: Se a pergunta mantiver o tema mas trocar de candidato "
    "(ex: 'e o Flávio?', 'e o Lula?'), formule a consulta para o novo candidato "
    "com o tema anterior.\n"
    "4. Não inclua mensagens de erro, abstenções ou metadados na consulta.\n"
    "5. Mantenha a pergunta em português, concisa, neutra e sem adicionar informações externas.\n"
    "6. Responda APENAS com a pergunta de busca resultante em português, de forma concisa "
    "e direta, sem introduções ou aspas."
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
