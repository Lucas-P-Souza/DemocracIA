from __future__ import annotations

import streamlit as st

from democracia.app.helpers import load_candidates


def main() -> None:
    st.set_page_config(
        page_title="DemocracIA",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("DemocracIA — Eleições Presidenciais 2026")
    st.markdown(
        "**Consulta aos planos de governo protocolados pelos candidatos no TSE, "
        "com citações conferidas no texto original.**"
    )

    st.info(
        "**Aviso de Neutralidade e Uso Cívico:**\n\n"
        "Ferramenta independente e educacional, sem vínculo com o TSE. Não recomenda voto. "
        "As respostas são geradas por IA a partir dos planos de governo protocolados no TSE e "
        "podem conter erros — confira sempre a fonte citada. Cada citação é conferida "
        "literalmente no texto do plano; quando nada verificável é encontrado, o sistema se abstém."
    )

    st.markdown("### Candidatos Carregados no Sistema")
    candidates = load_candidates()

    if not candidates:
        st.warning("Nenhum candidato configurado em config/candidates.yaml.")
    else:
        cols = st.columns(len(candidates))
        for idx, cand in enumerate(candidates):
            with cols[idx]:
                st.markdown(f"#### {cand.ballot_name or cand.name}")
                if cand.status_note:
                    st.caption(cand.status_note)
                st.markdown(f"**Nome:** {cand.name}")
                st.markdown(f"**Partido:** {cand.party} ({cand.party_acronym})")
                st.markdown(f"**Número:** {cand.number or '-'}")
                if cand.source_url:
                    st.markdown(f"[Plano de governo no TSE]({cand.source_url})")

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
            "com textos mascarados e a página do plano revelada ao final."
        )
        st.markdown("Acesse através do menu lateral: **3_Jogo**.")


if __name__ == "__main__":
    main()
