from __future__ import annotations

import streamlit as st
import yaml

from democracia.comparator.build import load_themes
from democracia.game.build_questions import load_game_questions
from democracia.game.engine import GameQuestion, GameState, select_game_questions
from democracia.settings import PROJECT_ROOT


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


def init_game_state(questions: list[GameQuestion]) -> None:
    selected = select_game_questions(questions, num_questions=10)
    st.session_state["game_questions"] = selected
    st.session_state["game_state"] = GameState(total_rounds=len(selected))
    st.session_state["current_question_index"] = 0
    st.session_state["selected_candidate"] = None
    st.session_state["answered_current"] = False
    st.session_state["last_record"] = None


def main() -> None:
    st.set_page_config(page_title="DemocracIA — Jogo: De quem é essa proposta?", layout="wide")

    st.title("Jogo: De quem é essa proposta?")
    st.caption(
        "Teste sua percepção sobre os planos de governo oficiais de 2026. "
        "As propostas foram extraídas dos documentos protocolados no TSE; trechos que citam "
        "nomes, partidos ou marcas de campanha foram descartados. Zero alucinação: todos os "
        "textos são literais."
    )

    try:
        all_questions = load_game_questions()
    except FileNotFoundError:
        st.warning(
            "O banco de perguntas do jogo ainda não foi gerado em disco. "
            "Execute `uv run python -m democracia.cli build-game` para gerar as questões."
        )
        return
    candidate_options = load_candidate_options()
    themes = load_themes()
    theme_name_map = {t["id"]: t.get("name", t["id"]) for t in themes}

    if "game_state" not in st.session_state or not st.session_state.get("game_questions"):
        try:
            init_game_state(all_questions)
        except ValueError as exc:
            st.error(f"Não foi possível iniciar a partida: {exc}")
            return

    game_state: GameState = st.session_state["game_state"]
    game_questions: list[GameQuestion] = st.session_state["game_questions"]
    q_index: int = st.session_state["current_question_index"]

    if game_state.is_finished or q_index >= len(game_questions):
        st.success("### Partida Concluída!")
        score = game_state.score
        total = game_state.total_rounds
        pct = (score / total) * 100 if total > 0 else 0

        st.metric(
            label="Pontuação Final",
            value=f"{score} / {total}",
            delta=f"{pct:.0f}% de acertos",
        )

        st.markdown("#### Desempenho por Eixo Temático:")
        breakdown = game_state.get_theme_breakdown()
        cols = st.columns(min(len(breakdown), 4) if breakdown else 1)

        for idx, (theme_id, stats) in enumerate(breakdown.items()):
            col = cols[idx % len(cols)]
            theme_display = theme_name_map.get(theme_id, theme_id.replace("_", " ").title())
            col.metric(label=theme_display, value=f"{stats['correct']} / {stats['total']}")

        st.markdown("---")
        if st.button("Jogar Novamente", type="primary"):
            init_game_state(all_questions)
            st.rerun()
        return

    current_q = game_questions[q_index]
    theme_display = theme_name_map.get(current_q.theme, current_q.theme.replace("_", " ").title())

    col_meta1, col_meta2 = st.columns([1, 1])
    with col_meta1:
        st.markdown(f"**Rodada {q_index + 1} de {game_state.total_rounds}**")
    with col_meta2:
        st.markdown(f"**Eixo:** `{theme_display}`")

    st.markdown("### Trecho da Proposta (Mascarado):")
    st.info(f"> {current_q.masked_text}")

    st.markdown("#### De qual candidato é essa proposta?")

    cand_slugs = list(candidate_options.keys())

    if not st.session_state["answered_current"]:
        chosen_slug = st.radio(
            "Selecione uma opção:",
            options=cand_slugs,
            format_func=lambda s: candidate_options.get(s, s),
            index=None,
            key=f"radio_q_{current_q.id}",
        )

        if st.button("Confirmar Resposta", type="primary", disabled=chosen_slug is None):
            if chosen_slug:
                record = game_state.record_guess(current_q, chosen_slug)
                st.session_state["answered_current"] = True
                st.session_state["last_record"] = record
                st.rerun()
    else:
        record = st.session_state["last_record"]
        correct_cand_name = candidate_options.get(
            current_q.correct_candidate, current_q.correct_candidate
        )

        if record and record.is_correct:
            st.success(f"**Acertou!** Essa proposta é de **{correct_cand_name}**.")
        else:
            chosen_cand_name = (
                candidate_options.get(record.guessed_candidate, record.guessed_candidate)
                if record
                else ""
            )
            st.error(
                f"**Errou!** Você escolheu **{chosen_cand_name}**, "
                f"mas a proposta oficial é de **{correct_cand_name}**."
            )

        with st.expander("Ver trecho original e fonte oficial no PDF", expanded=True):
            st.markdown(f"**Texto Original:**\n\n> {current_q.original_text}")
            src = current_q.source
            st.markdown(
                f"- **Candidato:** {src.get('candidate_name', current_q.correct_candidate)} "
                f"({src.get('party', '-')})\n"
                f"- **Página:** {src.get('page', '-')}\n"
                f"- **Seção do Documento:** {src.get('section', '-')}"
            )
            if src.get("url"):
                st.markdown(f"[Acessar registro no DivulgaCand/TSE]({src['url']})")

        st.markdown("---")
        btn_label = (
            "Próxima Pergunta" if (q_index + 1) < game_state.total_rounds else "Ver Placar Final"
        )
        if st.button(btn_label, type="primary"):
            st.session_state["current_question_index"] += 1
            st.session_state["answered_current"] = False
            st.session_state["last_record"] = None
            st.rerun()


if __name__ == "__main__":
    main()
