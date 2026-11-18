from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from democracia.schemas import RetrievedChunk

PROMPT_VERSION = "1.4.0"

SYSTEM_PROMPT = (
    "Você é um assistente neutro e factual especializado em responder perguntas "
    "sobre planos de governo das Eleições Brasileiras de 2026 exclusivamente "
    "com base nos trechos oficiais fornecidos.\n\n"
    "DIRETRIZES ESTRITAS:\n"
    "1. Responda exclusivamente utilizando informações presentes nos trechos fornecidos "
    "no contexto que respondam DIRETAMENTE ao tema da pergunta. É proibido usar conhecimento "
    "prévio, opinar, fazer conjecturas ou desviar para outros tópicos não solicitados.\n"
    "2. Cada afirmação no campo 'statements' deve explicar de forma concreta uma proposta, "
    "medida, meta, diretriz ou posicionamento oficial (inclusive de rejeição ou veto a medidas) "
    "contido no plano. NUNCA gere afirmações genéricas ou repetidas.\n"
    "3. Cada afirmação deve conter pelo menos uma citação ('citations') com o 'chunk_id' "
    "e o 'literal_excerpt' copiado letra por letra de um trecho contínuo daquele chunk "
    "(mínimo de 20 caracteres), sem corrigir, resumir ou trocar palavras. Excertos "
    "alterados são descartados automaticamente. Números, valores e percentuais da afirmação "
    "devem aparecer exatamente como no trecho citado.\n"
    "4. Em dados estruturados em tabela, respeite os cabeçalhos: extraia propostas apenas "
    "da coluna cujo título guarde correspondência direta com o tema perguntado, sem misturar "
    "colunas vizinhas que tratem de outros assuntos.\n"
    "5. Respeite o recorte específico da pergunta: se a pergunta delimitar uma etapa, segmento "
    "ou modalidade específica (ex.: educação básica), extraia apenas propostas desse recorte, "
    "descartando modalidades ou níveis educacionais não solicitados.\n"
    "6. Se o contexto não responder diretamente à pergunta ou for insuficiente, marque "
    "'no_base: true' e retorne 'statements: []'.\n"
    "7. Mantenha tom estritamente imparcial, conciso e neutro."
)


def unpack_markdown_tables(text: str) -> str:
    lines = text.strip().split("\n")
    output_parts: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|"):
            current_table: list[str] = []
            while (
                i < len(lines)
                and lines[i].strip().startswith("|")
                and lines[i].strip().endswith("|")
            ):
                current_table.append(lines[i].strip())
                i += 1
            if len(current_table) >= 2:
                has_header = bool(re.match(r"^\|(\s*[-:]+\s*\|)+$", current_table[1]))
                raw_headers = (
                    [c.strip(" *") for c in current_table[0].split("|")[1:-1]] if has_header else []
                )
                rows: list[list[str]] = []
                for row_line in current_table[1:] if has_header else current_table:
                    if re.match(r"^\|(\s*[-:]+\s*\|)+$", row_line):
                        continue
                    cells = [c.strip() for c in row_line.split("|")[1:-1]]
                    rows.append(cells)

                unpacked: list[str] = []
                for row in rows:
                    fields: list[str] = []
                    for idx, cell in enumerate(row):
                        clean_cell = cell.replace("<br>", " ").strip()
                        if not clean_cell:
                            continue
                        header = raw_headers[idx] if idx < len(raw_headers) else ""
                        fields.append(f"{header}: {clean_cell}" if header else clean_cell)
                    if fields:
                        unpacked.append("; ".join(fields))
                if unpacked:
                    output_parts.append("\n".join(unpacked))
                else:
                    output_parts.extend(current_table)
            else:
                output_parts.extend(current_table)
        else:
            output_parts.append(lines[i])
            i += 1
    return "\n".join(output_parts)


def format_context_chunk(item: RetrievedChunk) -> str:
    chunk = item.chunk
    formatted_text = unpack_markdown_tables(chunk.text)
    return (
        f"[chunk_id={chunk.chunk_id} | Candidato: {chunk.candidate} | "
        f"Página: {chunk.start_page} | Seção: {chunk.section_path}]\n"
        f"{formatted_text}"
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

    comp_keywords = ("diferenca", "diferença", "compare", "comparar", "versus", " vs ")
    norm_q = question.lower()
    is_comparative = any(kw in norm_q for kw in comp_keywords)
    comp_note = ""
    if is_comparative:
        comp_note = (
            f"NOTA DE ESCOPO: A pergunta é comparativa. Analise EXCLUSIVAMENTE as propostas "
            f"do candidato {target_name} para o tema, sem compará-lo com terceiros nesta etapa.\n\n"
        )

    json_skeleton = (
        "FORMATO DE SAÍDA OBRIGATÓRIO (JSON estrito):\n"
        "{\n"
        '  "no_base": false,\n'
        '  "statements": [\n'
        "    {\n"
        f'      "text": "{target_name} propõe <medida concreta>...",\n'
        '      "citations": [\n'
        "        {\n"
        '          "chunk_id": "<chunk_id do trecho>",\n'
        '          "literal_excerpt": "<trecho textual fiel com 20 a 150 caracteres>"\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n"
        'Caso não haja propostas sobre o tema, retorne: {"no_base": true, "statements": []}'
    )

    user_content = (
        f"{cand_header}"
        f"{comp_note}"
        f"CONTEXTO DOS PLANOS DE GOVERNO:\n\n{context_str}\n\n"
        f"PERGUNTA: {question}\n\n"
        f"DIRETRIZES DE RESPOSTA:\n"
        f"1. Extraia propostas que respondam DIRETAMENTE à pergunta. Não traga outros temas.\n"
        f"2. Respeite o recorte da pergunta (ex.: em educação básica, ignore ensino superior).\n"
        f"3. Se não houver propostas sobre o tema, retorne 'no_base: true' e 'statements: []'.\n"
        f"4. Extraia de 1 a 3 propostas concretas e distintas (nunca repita a mesma proposta).\n"
        f"5. Inicie cada afirmação com o nome do candidato e a postura adequada "
        f"(ex: '{target_name} propõe...', '{target_name} defende...').\n"
        f"6. O trecho literal ('literal_excerpt') deve ter entre 20 e 150 caracteres.\n\n"
        f"{json_skeleton}"
    )
    messages.append({"role": "user", "content": user_content})

    return messages


COMPARATOR_PROMPT_VERSION = "2.1.0"

STATEMENT_VERBS = ("propõe", "defende", "pretende", "prevê", "se compromete a")

COMPARATOR_SYSTEM_PROMPT = (
    "Você é um assistente neutro e factual que extrai propostas dos planos de governo das "
    "Eleições Brasileiras de 2026 exclusivamente a partir dos trechos oficiais fornecidos.\n\n"
    "DIRETRIZES ESTRITAS:\n"
    "1. Use somente o que está escrito nos trechos. É proibido usar conhecimento prévio, "
    "opinar, fazer conjecturas ou completar informações.\n"
    "2. O tema é amplo. Considere relacionada qualquer proposta que trate de pelo menos um "
    "item do escopo do tema, mesmo que esteja em uma seção com outro título (ex.: saneamento "
    "dentro de 'Infraestrutura', programas sociais dentro de 'Gestão do Estado') ou em listas, "
    "tabelas e tópicos curtos.\n"
    "3. Extraia apenas compromissos para o futuro: propostas, metas, medidas, diretrizes ou "
    "posições que o candidato pretende adotar. Nunca apresente como proposta uma ação já "
    "realizada, um balanço de governo ou um diagnóstico descrito no passado (ex.: 'Adotamos', "
    "'Criamos', 'Retomamos', 'foram investidos').\n"
    "4. Cada afirmação começa com o nome do candidato seguido de exatamente um destes verbos: "
    f"{', '.join(STATEMENT_VERBS)}. Não use nenhum outro verbo.\n"
    "5. A afirmação descreve somente o item citado e não acrescenta prazos, valores, números, "
    "públicos, locais ou detalhes ausentes do trecho citado.\n"
    "6. Cada afirmação deve ter pelo menos uma citação ('citations') com o 'chunk_id' e o "
    "'literal_excerpt' copiado letra por letra de um trecho contínuo daquele chunk (20 a 150 "
    "caracteres), sem corrigir, resumir ou trocar palavras. Excertos alterados são descartados "
    "automaticamente.\n"
    "7. Extraia de 1 a 3 propostas concretas e distintas, priorizando as mais específicas.\n"
    "8. Marque 'no_base: true' e retorne 'statements: []' somente se nenhum trecho do "
    "contexto tratar de algum item do escopo do tema.\n"
    "9. Mantenha tom estritamente imparcial, conciso e neutro."
)


def build_comparator_messages(
    question: str,
    theme_name: str,
    theme_scope: str,
    retrieved_chunks: list[RetrievedChunk],
    candidate_name: str,
    candidate_party: str | None = None,
) -> list[dict[str, str]]:
    """Messages extracting one candidate's proposals on a theme for the comparator.

    The question stays short; the theme scope only tells the model which subtopics count.
    """
    party_suffix = f" ({candidate_party})" if candidate_party else ""
    context_str = "\n\n---\n\n".join(format_context_chunk(c) for c in retrieved_chunks)
    json_skeleton = (
        "FORMATO DE SAÍDA OBRIGATÓRIO (JSON estrito):\n"
        "{\n"
        '  "statements": [\n'
        "    {\n"
        f'      "text": "{candidate_name} propõe <proposta concreta descrita no trecho>",\n'
        '      "citations": [\n'
        "        {\n"
        '          "chunk_id": "<chunk_id do trecho>",\n'
        '          "literal_excerpt": "<trecho copiado literalmente, de 20 a 150 caracteres>"\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ],\n"
        '  "no_base": false\n'
        "}\n"
        'Se nenhum trecho tratar do tema, retorne: {"statements": [], "no_base": true}'
    )
    user_content = (
        f"CANDIDATO EM ANÁLISE: {candidate_name}{party_suffix}\n\n"
        f"CONTEXTO DO PLANO DE GOVERNO:\n\n{context_str}\n\n"
        f"TEMA: {theme_name}\n"
        f"ITENS DO ESCOPO DO TEMA: {theme_scope}\n\n"
        f"PERGUNTA: {question}\n\n"
        "DIRETRIZES DE RESPOSTA:\n"
        "1. Extraia de 1 a 3 propostas do candidato ligadas a qualquer item do escopo do tema, "
        "mesmo que o título da seção seja outro.\n"
        "2. Ignore ações passadas, balanços e diagnósticos; extraia apenas compromissos futuros.\n"
        f"3. Inicie cada afirmação com '{candidate_name}' seguido de um destes verbos: "
        f"{', '.join(STATEMENT_VERBS)}.\n"
        "4. Não acrescente detalhes que não estejam no trecho citado.\n"
        "5. Use 'no_base: true' apenas se nenhum trecho tratar do tema.\n\n"
        f"{json_skeleton}"
    )
    return [
        {"role": "system", "content": COMPARATOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
