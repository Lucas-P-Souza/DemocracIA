from __future__ import annotations

import streamlit as st
import yaml

from democracia.settings import PROJECT_ROOT


def load_candidates() -> list[dict[str, object]]:
    config_file = PROJECT_ROOT / "config" / "candidates.yaml"
    if not config_file.exists():
        return []
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("candidates", [])


def main() -> None:
    st.set_page_config(
        page_title="DemocracIA",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("DemocracIA — Eleições Presidenciais 2026")
    st.markdown(
        "**Assistente de Inteligência Artificial para consulta factual e auditável "
        "dos Planos de Governo registrados no TSE.**"
    )

    st.info(
        "**Aviso de Neutralidade e Uso Cívico:**\n\n"
        "Esta ferramenta tem finalidade exclusivamente informativa e educacional. "
        "As respostas baseiam-se unicamente no texto integral dos documentos oficiais protocolados "
        "pelos candidatos no Tribunal Superior Eleitoral (TSE). O sistema não emite opiniões, "
        "não faz juízos de valor e não recomenda voto. Todas as declarações são validadas "
        "por guardrails de verificação literal de citações."
    )

    st.markdown("### Candidatos Carregados no Sistema")
    candidates = load_candidates()

    if not candidates:
        st.warning("Nenhum candidato configurado em config/candidates.yaml.")
    else:
        cols = st.columns(len(candidates))
        for idx, cand in enumerate(candidates):
            with cols[idx]:
                st.markdown(f"#### {cand.get('ballot_name', cand.get('name'))}")
                st.markdown(f"**Nome:** {cand.get('name')}")
                st.markdown(f"**Partido:** {cand.get('party')} ({cand.get('party_acronym')})")
                st.markdown(f"**Número:** {cand.get('number', '-')}")
                source_url = cand.get("source_url")
                if source_url:
                    st.markdown(f"[Fonte Oficial TSE]({source_url})")

    st.markdown("---")
    st.markdown("### Módulos Disponíveis")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 1. Chatbot Factual")
        st.markdown(
            "Pergunte sobre qualquer tema de política pública e receba respostas "
            "com fontes exatas de página e verificação de citações."
        )
        st.markdown("Acesse através do menu lateral: **1_Chatbot**.")

    with col2:
        st.markdown("#### 2. Comparador Temático")
        st.markdown(
            "Compare lado a lado as propostas concretas de cada candidato por eixo "
            "(saúde, educação, segurança, economia)."
        )
        st.markdown("Acesse através do menu lateral: **2_Comparador**.")

    with col3:
        st.markdown("#### 3. Jogo 'De quem é essa proposta?'")
        st.markdown(
            "Teste seu conhecimento adivinhando qual candidato propôs cada medida "
            "com textos mascarados e fontes oficiais reveladas."
        )
        st.markdown("Acesse através do menu lateral: **3_Jogo**.")


if __name__ == "__main__":
    main()
