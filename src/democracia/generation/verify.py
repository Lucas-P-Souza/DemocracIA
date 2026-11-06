from __future__ import annotations

from typing import Any

import numpy as np
from rapidfuzz import fuzz

from democracia.schemas import Citation, GeneratedAnswer, RetrievedChunk, Statement
from democracia.settings import settings
from democracia.textutils import normalize

MIN_EXCERPT_LENGTH = 20
FUZZY_RATIO_THRESHOLD = 92.0


def verify_answer(
    generated: GeneratedAnswer,
    retrieved: list[RetrievedChunk],
) -> tuple[list[Statement], int]:
    """Verify citations in a generated answer against retrieved context chunks."""
    chunks_by_id = {item.chunk.chunk_id: item.chunk for item in retrieved}
    normalized_chunks = {cid: normalize(chunk.text) for cid, chunk in chunks_by_id.items()}

    verified_statements: list[Statement] = []
    discarded_statements_count = 0

    for statement in generated.statements:
        valid_citations: list[Citation] = []
        for citation in statement.citations:
            chunk = chunks_by_id.get(citation.chunk_id)
            if chunk is None:
                continue

            if len(citation.literal_excerpt.strip()) < MIN_EXCERPT_LENGTH:
                continue

            norm_excerpt = normalize(citation.literal_excerpt)
            if not norm_excerpt:
                continue

            norm_chunk = normalized_chunks[citation.chunk_id]
            is_match = (
                norm_excerpt in norm_chunk
                or fuzz.partial_ratio(norm_excerpt, norm_chunk) >= FUZZY_RATIO_THRESHOLD
            )
            if is_match:
                valid_citations.append(citation)

        if valid_citations:
            first_chunk = chunks_by_id.get(valid_citations[0].chunk_id)
            cand_slug = first_chunk.candidate if first_chunk else statement.candidate
            verified_statements.append(
                Statement(
                    candidate=cand_slug,
                    text=statement.text,
                    citations=valid_citations,
                )
            )
        else:
            discarded_statements_count += 1

    return verified_statements, discarded_statements_count


def filter_topic_drift(
    statements: list[Statement],
    question: str,
    embedder: Any,
    min_similarity: float | None = None,
) -> tuple[list[Statement], int]:
    """Filter out statements that drift away from the question's semantic topic."""
    threshold = min_similarity if min_similarity is not None else settings.topic_drift_threshold
    if not statements or embedder is None:
        return statements, 0

    q_emb = embedder.encode_query(question)
    texts = [s.text for s in statements]
    s_embs = embedder.encode_documents(texts)

    kept: list[Statement] = []
    discarded = 0
    for s, s_emb in zip(statements, s_embs, strict=False):
        sim = float(np.dot(q_emb, s_emb))
        if sim >= threshold:
            kept.append(s)
        else:
            discarded += 1

    return kept, discarded
