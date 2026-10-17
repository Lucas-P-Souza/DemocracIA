from __future__ import annotations

import streamlit as st
import yaml

from democracia.app.helpers import format_answer_markdown, rewrite_query
from democracia.generation.llm_client import get_llm_client
from democracia.generation.pipeline import answer
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.settings import PROJECT_ROOT, settings


@st.cache_resource
def get_embedder() -> Embedder:
    return Embedder(settings.embed_model, fp16=True)


@st.cache_resource
def get_reranker() -> Reranker:
    return Reranker(settings.rerank_model, fp16=True)


def load_candidate_options() -> dict[str, str]:
    config_file = PROJECT_ROOT / "config" / "candidates.yaml"
    if not config_file.exists():
        return {}
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    options = {}
    for c in data.get("candidates", []):
        display = f"{c.get('ballot_name', c.get('name'))} ({c.get('party_acronym')})"
        options[c["slug"]] = display
    return options


def main() -> None:
    st.set_page_config(page_title="DemocracIA — Chatbot", layout="wide")

    st.title("Chatbot com Citações Verificadas")
    st.caption(
        "Consulte os planos de governo com garantia de verificabilidade por código. "
        "Cada afirmação vincula-se a citações literais dos documentos do TSE."
    )

    candidate_options = load_candidate_options()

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
                with st.expander("Fontes documentais comprovadas"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**{src['candidate'].upper()}** — Página {src['page']} "
                            f"(*{src['section']}*)\n\n"
                            f"> {src['text']}"
                        )

    user_query = st.chat_input("Dúvida sobre os planos de governo (ex: propostas de saúde)")

    if user_query:
        st.chat_message("user").markdown(user_query)

        chat_history = [
            {"role": m["role"], "content": m["content"]} for m in st.session_state["messages"]
        ]

        llm_client = get_llm_client(component="chatbot")
        rewritten_query = rewrite_query(user_query, chat_history, client=llm_client)

        if rewritten_query != user_query:
            with st.expander("Detalhes Técnicos: Consulta Reescrita"):
                st.write(f"**Pergunta original:** {user_query}")
                st.write(f"**Consulta contextualizada:** {rewritten_query}")

        with st.chat_message("assistant"):
            with st.spinner("Buscando trechos oficiais e verificando guardrails..."):
                embedder = get_embedder()
                reranker = get_reranker()

                result = answer(
                    question=rewritten_query,
                    candidates=selected_candidates if selected_candidates else None,
                    history=chat_history,
                    client=llm_client,
                    embedder=embedder,
                    reranker=reranker,
                )

                formatted_text = format_answer_markdown(result)
                st.markdown(formatted_text)

                sources_payload: list[dict[str, object]] = []
                if result.sources and not result.abstain:
                    with st.expander("Fontes documentais comprovadas"):
                        seen_chunks: set[str] = set()
                        for s in result.sources:
                            cid = s.chunk.chunk_id
                            if cid in seen_chunks:
                                continue
                            seen_chunks.add(cid)
                            src_info = {
                                "candidate": s.chunk.candidate,
                                "page": s.chunk.start_page,
                                "section": s.chunk.section_path,
                                "text": s.chunk.text,
                            }
                            sources_payload.append(src_info)
                            st.markdown(
                                f"**{s.chunk.candidate.upper()}** — Página {s.chunk.start_page} "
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
                "sources": sources_payload,
            }
        )


if __name__ == "__main__":
    main()
