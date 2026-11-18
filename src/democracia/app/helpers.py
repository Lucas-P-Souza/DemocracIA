from __future__ import annotations

from collections.abc import Mapping

from democracia.candidates import load_candidates
from democracia.generation.reporting import describe_discards, describe_skipped_candidates
from democracia.schemas import Answer, Candidate

__all__ = [
    "answer_history_summary",
    "candidate_label",
    "format_answer_markdown",
    "load_candidates",
]


def candidate_label(candidate: Candidate) -> str:
    label = f"{candidate.ballot_name or candidate.name} ({candidate.party_acronym})"
    if candidate.status_note:
        label += f" — {candidate.status_note}"
    return label


def _note(text: str) -> str:
    return f"*(Nota: {text})*" if text else ""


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
    discard_note = _note(describe_discards(answer))
    if answer.abstain:
        reason = (
            answer.abstain_reason
            or "O plano de governo não aborda este tema com relevância suficiente."
        )
        msg = f"**Abstenção:** {reason}"
        return f"{msg}\n\n{discard_note}" if discard_note else msg

    if candidates is None:
        candidates = {c.slug: c for c in load_candidates()}
    skipped_names = [
        (meta.ballot_name or meta.name) if (meta := candidates.get(slug)) else slug
        for slug in answer.skipped_candidates
    ]
    skipped_note = _note(describe_skipped_candidates(skipped_names))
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

    for note in (skipped_note, discard_note):
        if note:
            lines.append(f"\n\n{note}")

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
