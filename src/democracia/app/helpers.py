from __future__ import annotations

import unicodedata
from collections.abc import Mapping

import yaml

from democracia.schemas import Answer, Candidate, DiscardReason
from democracia.settings import PROJECT_ROOT

DISCARD_REASON_LABELS: dict[DiscardReason, str] = {
    "unverified_citation": "citação não encontrada literalmente no plano",
    "unsupported_number": "número ausente do trecho citado",
    "topic_drift": "fora do tema da pergunta",
    "cross_attribution": "atribuída a outro candidato",
    "duplicate": "repetida",
}


def _sort_key(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def load_candidates() -> list[Candidate]:
    """Candidates from config/candidates.yaml, sorted alphabetically by ballot name."""
    config_file = PROJECT_ROOT / "config" / "candidates.yaml"
    if not config_file.exists():
        return []
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    candidates = [Candidate(**c) for c in data.get("candidates", [])]
    return sorted(candidates, key=lambda c: _sort_key(c.ballot_name or c.name))


def candidate_label(candidate: Candidate) -> str:
    label = f"{candidate.ballot_name or candidate.name} ({candidate.party_acronym})"
    if candidate.status_note:
        label += f" — {candidate.status_note}"
    return label


def describe_discards(answer: Answer) -> str:
    count = answer.discarded_statements_count
    if count <= 0:
        return ""
    reasons = [
        f"{n} {DISCARD_REASON_LABELS[reason]}"
        for reason, n in answer.discard_reasons.items()
        if n > 0 and reason in DISCARD_REASON_LABELS
    ]
    detail = (
        "; ".join(reasons)
        if reasons
        else "citação não encontrada no texto, número sem respaldo, fuga do tema, "
        "atribuição a outro candidato ou repetição"
    )
    return (
        f"*(Nota: {count} afirmação(ões) gerada(s) pelo modelo foram descartadas na "
        f"verificação automática: {detail}.)*"
    )


def _citation_badges(citation_ids: list[str], index_map: dict[str, int]) -> str:
    badges: list[str] = []
    for chunk_id in citation_ids:
        if chunk_id not in index_map:
            index_map[chunk_id] = len(index_map) + 1
        badges.append(f"[{index_map[chunk_id]}]")
    return "".join(badges)


def format_answer_markdown(
    answer: Answer, candidates: Mapping[str, Candidate] | None = None
) -> str:
    """Format an Answer as Markdown, grouping statements by candidate with citation badges."""
    discard_note = describe_discards(answer)
    if answer.abstain:
        reason = (
            answer.abstain_reason
            or "O plano de governo não aborda este tema com relevância suficiente."
        )
        msg = f"**Abstenção:** {reason}"
        return f"{msg}\n\n{discard_note}" if discard_note else msg

    if candidates is None:
        candidates = {c.slug: c for c in load_candidates()}
    chunk_candidate_map = {s.chunk.chunk_id: s.chunk.candidate for s in answer.sources}
    chunk_index_map: dict[str, int] = {}

    statement_candidates: list[str | None] = []
    for stmt in answer.verified_statements:
        cand = next(
            (
                chunk_candidate_map[cit.chunk_id]
                for cit in stmt.citations
                if cit.chunk_id in chunk_candidate_map
            ),
            stmt.candidate,
        )
        statement_candidates.append(cand)

    distinct_candidates = list(dict.fromkeys(c for c in statement_candidates if c is not None))

    lines: list[str] = []
    if len(distinct_candidates) > 1:
        for cand in distinct_candidates:
            meta = candidates.get(cand)
            lines.append(f"### {candidate_label(meta) if meta else cand.upper()}")
            for stmt, stmt_cand in zip(
                answer.verified_statements, statement_candidates, strict=True
            ):
                if stmt_cand != cand:
                    continue
                badges = _citation_badges([c.chunk_id for c in stmt.citations], chunk_index_map)
                lines.append(f"• {stmt.text} {badges}".strip())
    else:
        only = candidates.get(distinct_candidates[0]) if distinct_candidates else None
        if only is not None and only.status_note:
            lines.append(f"*{candidate_label(only)}*")
        for stmt in answer.verified_statements:
            badges = _citation_badges([c.chunk_id for c in stmt.citations], chunk_index_map)
            lines.append(f"• {stmt.text} {badges}".strip())

    if discard_note:
        lines.append(f"\n\n{discard_note}")

    return "\n\n".join(lines).strip()


def answer_history_summary(answer: Answer, candidates: Mapping[str, Candidate]) -> str:
    """Plain-text digest of verified statements, used as assistant context for query rewriting."""
    if answer.abstain:
        return ""
    lines: list[str] = []
    for stmt in answer.verified_statements:
        meta = candidates.get(stmt.candidate or "")
        name = (meta.ballot_name or meta.name) if meta else (stmt.candidate or "")
        lines.append(f"{name}: {stmt.text}" if name else stmt.text)
    return "\n".join(lines)
