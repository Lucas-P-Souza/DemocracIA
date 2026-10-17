from __future__ import annotations

import streamlit as st
import yaml

from democracia.comparator import load_comparison
from democracia.settings import PROJECT_ROOT


def load_themes() -> list[dict[str, str]]:
    config_file = PROJECT_ROOT / "config" / "themes.yaml"
    if not config_file.exists():
        return []
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("themes", [])


def load_candidate_options() -> dict[str, str]:
    config_file = PROJECT_ROOT / "config" / "candidates.yaml"
    if not config_file.exists():
        return {}
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    options: dict[str, str] = {}
    for c in data.get("candidates", []):
        display = f"{c.get('ballot_name', c.get('name'))} ({c.get('party_acronym')})"
        options[c["slug"]] = display
    return options


def main() -> None:
    st.set_page_config(page_title="DemocracIA — Comparador Temático", layout="wide")

    st.title("Comparador Temático Multi-Candidato")
    st.caption(
        "Compare lado a lado as propostas oficiais dos candidatos por eixo temático. "
        "Todos os tópicos são pré-computados offline e auditados por "
        "guardrails de verificação de citações."
    )

    themes = load_themes()
    candidate_options = load_candidate_options()

    if not themes:
        st.error("Nenhum tema encontrado em config/themes.yaml.")
        return

    theme_dict = {
        t["id"]: f"{t.get('name', t['id'])} — {t.get('description', '')[:70]}..." for t in themes
    }

    col_theme, col_cand = st.columns([1, 1])

    with col_theme:
        selected_theme_id = st.selectbox(
            "Selecione o Eixo Temático:",
            options=list(theme_dict.keys()),
            format_func=lambda tid: theme_dict.get(tid, tid),
        )

    with col_cand:
        selected_slugs = st.multiselect(
            "Candidatos para comparar:",
            options=list(candidate_options.keys()),
            default=list(candidate_options.keys()),
            format_func=lambda s: candidate_options.get(s, s),
        )

    if not selected_theme_id:
        return

    selected_theme_meta = next((t for t in themes if t["id"] == selected_theme_id), {})
    st.info(
        f"**{selected_theme_meta.get('name', selected_theme_id)}**\n\n"
        f"*{selected_theme_meta.get('description', '')}*"
    )

    comparison_data = load_comparison(selected_theme_id)

    if not comparison_data:
        st.warning(
            f"O comparativo para o tema '{selected_theme_id}' ainda não foi gerado em disco. "
            "Execute `uv run python -m democracia.cli build-comparisons` "
            "para pré-computar os resumos."
        )
        return

    st.markdown("---")
    candidates_dict = comparison_data.get("candidates", {})

    active_slugs = [s for s in selected_slugs if s in candidates_dict]
    if not active_slugs:
        st.info("Nenhum dos candidatos selecionados possui dados computados para este tema.")
        return

    cols = st.columns(len(active_slugs))

    for idx, slug in enumerate(active_slugs):
        cand_data = candidates_dict[slug]
        with cols[idx]:
            st.markdown(f"### {cand_data.get('candidate_name', slug)}")
            st.markdown(f"**Partido:** `{cand_data.get('party', '-')}`")

            if not cand_data.get("covered", False):
                st.warning(
                    "O plano oficial do candidato não aborda este tema com relevância suficiente."
                )
                continue

            statements = cand_data.get("statements", [])
            if not statements:
                st.warning("Nenhuma proposta concreta identificada nos trechos analisados.")
                continue

            st.markdown("#### Propostas Verificadas:")
            for s_idx, stmt in enumerate(statements, start=1):
                st.markdown(f"**{s_idx}.** {stmt.get('text', '')}")

            sources = cand_data.get("sources", [])
            if sources:
                with st.expander(f"Fontes ({len(sources)} trechos do PDF)"):
                    for src in sources:
                        st.markdown(
                            f"**Página {src.get('page', '-')}** — *{src.get('section', '')}*\n\n"
                            f"> {src.get('text', '')}"
                        )


if __name__ == "__main__":
    main()
