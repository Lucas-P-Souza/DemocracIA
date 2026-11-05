from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from democracia.schemas import RetrievedChunk

PROMPT_VERSION = "1.1.0"

SYSTEM_PROMPT = (
    "Você é um assistente neutro e factual especializado em responder perguntas "
    "sobre planos de governo das Eleições Brasileiras de 2026 exclusivamente "
    "com base nos trechos oficiais fornecidos.\n\n"
    "DIRETRIZES ESTRITAS:\n"
    "1. Responda exclusivamente utilizando informações presentes nos trechos fornecidos "
    "no contexto que respondam DIRETAMENTE ao tema da pergunta. É proibido usar conhecimento "
    "prévio, opinar, fazer conjecturas ou desviar para outros tópicos não solicitados.\n"
    "2. Cada afirmação no campo 'statements' deve explicar de forma concreta uma proposta, "
    "medida, meta ou diretriz contida no plano. NUNCA gere afirmações genéricas ou repetidas. "
    "Explique O QUE o candidato propõe ou defende concretamente com base no texto.\n"
    "3. Cada afirmação deve conter pelo menos uma citação ('citations') com o 'chunk_id' "
    "e o 'literal_excerpt' correspondendo a uma cópia textual fiel (mínimo de 20 caracteres) "
    "presente naquele trecho.\n"
    "4. Se o contexto não responder diretamente à pergunta ou for insuficiente, marque "
    "'no_base: true' e retorne 'statements: []'.\n"
    "5. Mantenha tom estritamente imparcial, conciso e neutro."
)


def format_context_chunk(item: RetrievedChunk) -> str:
    chunk = item.chunk
    return (
        f"[chunk_id={chunk.chunk_id} | Candidato: {chunk.candidate} | "
        f"Página: {chunk.start_page} | Seção: {chunk.section_path}]\n"
        f"{chunk.text}"
    )


def build_generation_messages(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    candidate_name: str | None = None,
    candidate_party: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        for entry in history[-4:]:
            content = entry.get("content", "")
            if "abstenção" in content.lower():
                continue
            messages.append({"role": entry["role"], "content": content})

    context_blocks = [format_context_chunk(c) for c in retrieved_chunks]
    context_str = "\n\n---\n\n".join(context_blocks)

    cand_header = ""
    target_name = candidate_name or (
        retrieved_chunks[0].chunk.candidate if retrieved_chunks else "O candidato"
    )
    if candidate_name:
        party_suffix = f" ({candidate_party})" if candidate_party else ""
        cand_header = f"CANDIDATO EM ANÁLISE: {candidate_name}{party_suffix}\n\n"

    user_content = (
        f"{cand_header}"
        f"CONTEXTO DOS PLANOS DE GOVERNO:\n\n{context_str}\n\n"
        f"PERGUNTA: {question}\n\n"
        f"DIRETRIZES DE RESPOSTA:\n"
        f"1. Extraia propostas que respondam DIRETAMENTE à pergunta. Não traga outros temas.\n"
        f"2. Se não houver propostas sobre o tema, retorne 'no_base: true' e 'statements: []'.\n"
        f"3. Extraia de 1 a 3 propostas concretas e distintas (nunca repita a mesma proposta).\n"
        f"4. Inicie cada afirmação com o nome do candidato (ex: '{target_name} propõe...').\n"
        f"5. O trecho literal ('literal_excerpt') deve ser fiel e objetivo (20 a 150 caracteres).\n"
        f"Gere a resposta estruturada conforme o esquema JSON solicitado."
    )
    messages.append({"role": "user", "content": user_content})

    return messages
