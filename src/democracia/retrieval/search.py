import re
from collections.abc import Sequence

from democracia.indexing.embed import Embedder
from democracia.ingestion.structure import is_toc_title
from democracia.retrieval.hybrid import retrieve
from democracia.retrieval.rerank import Reranker
from democracia.schemas import Chunk, RetrievedChunk
from democracia.settings import settings

_TOC_LINE_RE = re.compile(r"(?:\.{5,}|…{2,})\s*\**\s*\d{1,3}|\|\s*\d{1,3}\s*\|\s*$")
_TABLE_RULE_RE = re.compile(r"^\|?[\s\-:|]+\|?$")


def _is_table_of_contents(chunk: Chunk) -> bool:
    """A chunk is a table of contents if its top section is one or most lines are page entries."""
    top_level = chunk.section_path.split(" > ", 1)[0]
    if top_level and is_toc_title(top_level):
        return True
    lines = [
        line.strip()
        for line in chunk.text.split("\n")
        if line.strip() and not _TABLE_RULE_RE.match(line.strip())
    ]
    entries = sum(bool(_TOC_LINE_RE.search(line)) for line in lines)
    return len(lines) >= 2 and entries / len(lines) >= 0.5


def search(
    query: str,
    candidates: list[str],
    top_k_per_candidate: int = 5,
    use_dense: bool = True,
    use_bm25: bool = True,
    use_rerank: bool = True,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> dict[str, list[RetrievedChunk]]:
    """Execute hybrid retrieval followed by optional cross-encoder reranking per candidate."""
    own_embedder = False
    if use_dense and embedder is None:
        embedder = Embedder(settings.embed_model, device="cpu", fp16=False)
        own_embedder = True

    query_embedding: list[float] = []
    if use_dense and embedder:
        query_embedding = embedder.encode_query(query).tolist()
        if own_embedder:
            embedder.unload()

    hybrid_results = retrieve(
        query_text=query,
        query_embedding=query_embedding,
        candidates=candidates,
        k=settings.retrieve_k_per_candidate,
        use_dense=use_dense,
        use_bm25=use_bm25,
    )

    final_results: dict[str, list[RetrievedChunk]] = {}

    own_reranker = False
    if use_rerank and reranker is None:
        reranker = Reranker(settings.rerank_model, fp16=True)
        own_reranker = True

    for candidate, chunks in hybrid_results.items():
        if not chunks:
            final_results[candidate] = []
            continue

        substantive = [c for c in chunks if not _is_table_of_contents(c.chunk)]
        candidate_chunks = substantive if substantive else chunks

        if use_rerank and reranker:
            final_results[candidate] = reranker.rerank(
                query, candidate_chunks, top_k=top_k_per_candidate
            )
        else:
            final_results[candidate] = candidate_chunks[:top_k_per_candidate]

    if own_reranker and reranker:
        reranker.unload()

    return final_results


def fuse_query_results(results: Sequence[Sequence[RetrievedChunk]]) -> list[RetrievedChunk]:
    """Union of the hits of several queries, ordered by RRF score summed across queries."""
    fused: dict[str, RetrievedChunk] = {}
    for hits in results:
        for item in hits:
            chunk_id = item.chunk.chunk_id
            current = fused.get(chunk_id)
            if current is None:
                fused[chunk_id] = item.model_copy()
                continue
            current.rrf_score = (current.rrf_score or 0.0) + (item.rrf_score or 0.0)
            current.dense_score = max(
                (s for s in (current.dense_score, item.dense_score) if s is not None), default=None
            )
            current.bm25_score = max(
                (s for s in (current.bm25_score, item.bm25_score) if s is not None), default=None
            )
    return sorted(fused.values(), key=lambda item: item.rrf_score or 0.0, reverse=True)


def multi_query_search(
    queries: Sequence[str],
    query_embeddings: Sequence[Sequence[float]],
    rerank_query: str,
    candidate: str,
    reranker: Reranker,
    k: int | None = None,
) -> list[RetrievedChunk]:
    """Hybrid retrieval with several queries for one candidate, reranked as a single pool.

    Each query contributes its own top `k` hybrid hits; the union, without tables of
    contents, is reranked against `rerank_query` and returned whole, best first.
    """
    if len(queries) != len(query_embeddings):
        raise ValueError("Each retrieval query needs exactly one embedding.")
    per_query = [
        retrieve(
            query_text=query,
            query_embedding=list(embedding),
            candidates=[candidate],
            k=k or settings.retrieve_k_per_candidate,
        ).get(candidate, [])
        for query, embedding in zip(queries, query_embeddings, strict=True)
    ]
    pool = fuse_query_results(per_query)
    substantive = [item for item in pool if not _is_table_of_contents(item.chunk)] or pool
    return reranker.rerank(rerank_query, substantive, top_k=len(substantive))
