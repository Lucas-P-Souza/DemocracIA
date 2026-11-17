import logging

from democracia.indexing.bm25 import query_bm25
from democracia.indexing.store import get_chunks_by_ids, query_dense
from democracia.schemas import Chunk, RetrievedChunk
from democracia.settings import settings

logger = logging.getLogger(__name__)


def retrieve(
    query_text: str,
    query_embedding: list[float],
    candidates: list[str],
    k: int = 30,
    use_dense: bool = True,
    use_bm25: bool = True,
) -> dict[str, list[RetrievedChunk]]:
    """Run per-candidate dense and sparse retrieval fused via Reciprocal Rank Fusion (RRF)."""
    results_by_candidate: dict[str, list[RetrievedChunk]] = {}
    rrf_k = settings.rrf_k

    for candidate in candidates:
        dense_scores: dict[str, dict[str, float | int]] = {}
        bm25_scores: dict[str, dict[str, float | int]] = {}

        if use_dense:
            dense_results = query_dense(query_embedding, candidate=candidate, k=k)
            for rank, res in enumerate(dense_results):
                dense_scores[res["id"]] = {"rank": rank + 1, "score": res["score"]}

        if use_bm25:
            bm25_results = query_bm25(query_text, candidate=candidate, k=k)
            for rank, res in enumerate(bm25_results):
                bm25_scores[res["id"]] = {"rank": rank + 1, "score": res["score"]}

        all_ids = set(dense_scores.keys()) | set(bm25_scores.keys())

        rrf_scores: dict[str, float] = {}
        for chunk_id in all_ids:
            score = 0.0
            if chunk_id in dense_scores:
                score += 1.0 / (rrf_k + dense_scores[chunk_id]["rank"])
            if chunk_id in bm25_scores:
                score += 1.0 / (rrf_k + bm25_scores[chunk_id]["rank"])
            rrf_scores[chunk_id] = score

        sorted_ids = sorted(all_ids, key=lambda x: rrf_scores[x], reverse=True)[:k]
        if not sorted_ids:
            results_by_candidate[candidate] = []
            continue

        chunks_data = get_chunks_by_ids(sorted_ids)
        chunks_dict = {c["id"]: c for c in chunks_data}

        retrieved_chunks: list[RetrievedChunk] = []
        missing = [chunk_id for chunk_id in sorted_ids if chunk_id not in chunks_dict]
        if missing:
            logger.warning(
                "Skipping %d chunk IDs for '%s' absent from the vector store; reindex needed.",
                len(missing),
                candidate,
            )
        for chunk_id in sorted_ids:
            if chunk_id not in chunks_dict:
                continue
            c_data = chunks_dict[chunk_id]
            meta = c_data["metadata"]

            chunk = Chunk(
                chunk_id=chunk_id,
                candidate=meta["candidate"],
                party=meta["party"],
                start_page=meta["start_page"],
                end_page=meta["end_page"],
                section_path=meta["section_path"],
                chunk_type=meta["chunk_type"],
                text=c_data["text"],
                token_count=meta["token_count"],
                theme=meta.get("theme"),
                theme_score=meta.get("theme_score"),
                is_proposal=meta.get("is_proposal"),
                proposal_score=meta.get("proposal_score"),
            )

            retrieved_chunks.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=dense_scores.get(chunk_id, {}).get("score"),  # type: ignore[arg-type]
                    bm25_score=bm25_scores.get(chunk_id, {}).get("score"),  # type: ignore[arg-type]
                    rrf_score=rrf_scores[chunk_id],
                    rerank_score=None,
                )
            )

        results_by_candidate[candidate] = retrieved_chunks

    return results_by_candidate
