from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from democracia.schemas import RetrievedChunk

PROMPT_VERSION = "1.0.0"

SYSTEM_PROMPT = (
    "Você é um assistente neutro e factual especializado em responder perguntas "
    "sobre planos de governo das Eleições Brasileiras de 2026 exclusivamente "
    "com base nos trechos oficiais fornecidos.\n\n"
    "DIRETRIZES ESTRITAS:\n"
    "1. Responda exclusivamente utilizando informações presentes nos trechos fornecidos "
    "no contexto. É proibido usar conhecimento prévio, opinar ou fazer conjecturas.\n"
    "2. Cada afirmação no campo 'statements' deve expressar um fato comprovado e "
    "conter pelo menos uma citação ('citations').\n"
    "3. Cada citação deve ter o 'chunk_id' do trecho e o 'literal_excerpt' correspondendo "
    "a uma cópia textual fiel (mínimo de 20 caracteres) presente naquele trecho.\n"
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

    user_content = (
        f"CONTEXTO DOS PLANOS DE GOVERNO:\n\n{context_str}\n\n"
        f"PERGUNTA: {question}\n\n"
        "Gere a resposta estruturada conforme o esquema JSON solicitado."
    )
    messages.append({"role": "user", "content": user_content})

    return messages
