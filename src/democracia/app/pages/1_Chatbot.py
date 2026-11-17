from __future__ import annotations

import streamlit as st

from democracia.app.helpers import (
    answer_history_summary,
    candidate_label,
    format_answer_markdown,
    load_candidates,
)
from democracia.generation.llm_client import LLMUnavailableError, get_llm_client
from democracia.generation.pipeline import answer
from democracia.generation.query_rewrite import rewrite_query
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.settings import settings

LLM_UNAVAILABLE_MESSAGE = (
    "O modelo de linguagem está indisponível no momento. "
    "Verifique se o Ollama está em execução e tente novamente."
)


@st.cache_resource
def get_embedder() -> Embedder:
    return Embedder(settings.embed_model, fp16=True)


@st.cache_resource
def get_reranker() -> Reranker:
    return Reranker(settings.rerank_model, fp16=True)


def main() -> None:
    st.set_page_config(page_title="DemocracIA — Chatbot", layout="wide")

    st.title("Chatbot com Citações Verificadas")
    st.caption(
        "Ferramenta independente e educacional. Não recomenda voto. As respostas são geradas "
        "por IA a partir dos planos de governo protocolados no TSE e podem conter erros — "
        "confira sempre a fonte citada."
    )

    candidates_by_slug = {c.slug: c for c in load_candidates()}
    candidate_options = {slug: candidate_label(c) for slug, c in candidates_by_slug.items()}

    with st.sidebar:
        st.subheader("Configurações da Consulta")
        selected_candidates = st.multiselect(
            "Filtrar por candidato:",
            options=list(candidate_options.keys()),
            default=list(candidate_options.keys()),
            format_func=lambda slug: candidate_options.get(slug, slug),
        )

        st.markdown("---")
        st.markdown(f"**Provedor LLM:** `{settings.llm_provider}`")
        st.markdown(f"**Modelo:** `{settings.llm_model}`")
        st.markdown(f"**Device Policy:** `{settings.device_policy}`")

        if st.button("Limpar Histórico", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Trechos citados dos planos"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['label']}** — Página {src['page']} "
                            f"(*{src['section']}*)\n\n"
                            f"> {src['text']}"
                        )

    user_query = st.chat_input(
        "Dúvida sobre os planos de governo (ex: propostas de saúde)",
        disabled=not selected_candidates,
    )
    if not selected_candidates:
        st.warning("Selecione ao menos um candidato para enviar perguntas.")

    if user_query:
        st.chat_message("user").markdown(user_query)

        chat_history = [
            {"role": m["role"], "content": m.get("history", m["content"])}
            for m in st.session_state["messages"]
        ]

        llm_client = get_llm_client(component="chatbot")
        try:
            rewritten_query = rewrite_query(user_query, chat_history, client=llm_client)
        except LLMUnavailableError:
            st.error(LLM_UNAVAILABLE_MESSAGE)
            return

        if rewritten_query != user_query:
            with st.expander("Detalhes Técnicos: Consulta Reescrita"):
                st.write(f"**Pergunta original:** {user_query}")
                st.write(f"**Consulta contextualizada:** {rewritten_query}")

        with st.chat_message("assistant"):
            with st.spinner("Buscando trechos nos planos e conferindo as citações..."):
                embedder = get_embedder()
                reranker = get_reranker()

                try:
                    result = answer(
                        question=rewritten_query,
                        candidates=selected_candidates,
                        client=llm_client,
                        embedder=embedder,
                        reranker=reranker,
                    )
                except LLMUnavailableError:
                    st.error(LLM_UNAVAILABLE_MESSAGE)
                    return

                formatted_text = format_answer_markdown(result, candidates_by_slug)
                st.markdown(formatted_text)

                sources_payload: list[dict[str, object]] = []
                if result.sources and not result.abstain:
                    with st.expander("Trechos citados dos planos"):
                        seen_chunks: set[str] = set()
                        for s in result.sources:
                            cid = s.chunk.chunk_id
                            if cid in seen_chunks:
                                continue
                            seen_chunks.add(cid)
                            meta = candidates_by_slug.get(s.chunk.candidate)
                            label = candidate_label(meta) if meta else s.chunk.candidate
                            src_info = {
                                "label": label,
                                "page": s.chunk.start_page,
                                "section": s.chunk.section_path,
                                "text": s.chunk.text,
                            }
                            sources_payload.append(src_info)
                            st.markdown(
                                f"**{label}** — Página {s.chunk.start_page} "
                                f"(*{s.chunk.section_path}*)\n\n"
                                f"> {s.chunk.text}"
                            )

        st.session_state["messages"].append(
            {
                "role": "user",
                "content": user_query,
            }
        )
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": formatted_text,
                "history": answer_history_summary(result, candidates_by_slug),
                "sources": sources_payload,
            }
        )


if __name__ == "__main__":
    main()
