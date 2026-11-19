import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from democracia.evaluation.golden_set import GoldenItem
from democracia.schemas import Answer, Chunk
from democracia.textutils import normalize

RECALL_KS = (3, 5, 10)
NDCG_K = 10


def is_text_hit(item: GoldenItem, chunk: Chunk) -> bool:
    """The chunk contains the golden key excerpt."""
    return bool(item.key_excerpt) and normalize(item.key_excerpt) in normalize(chunk.text)


def overlaps_expected_pages(item: GoldenItem, chunk: Chunk) -> bool:
    if item.expected_pages is None:
        return False
    start, end = item.expected_pages
    return chunk.start_page <= end and chunk.end_page >= start


def is_retrieval_hit(item: GoldenItem, chunk: Chunk, *, page_overlap: bool = False) -> bool:
    """A chunk is a hit when it contains the key excerpt.

    Sharing a page with the excerpt is weaker evidence, since a page holds several
    unrelated proposals, so it counts only with `page_overlap=True`.
    """
    return is_text_hit(item, chunk) or (page_overlap and overlaps_expected_pages(item, chunk))


def _first_hit_metrics(
    ranks: Sequence[int], ks: Sequence[int], prefix: str = ""
) -> dict[str, float]:
    first = min(ranks) if ranks else None
    metrics = {f"{prefix}recall@{k}": float(first is not None and first <= k) for k in ks}
    metrics[f"{prefix}mrr"] = 1.0 / first if first else 0.0
    return metrics


def ndcg(ranks: Sequence[int], k: int = NDCG_K) -> float:
    """Binary-relevance nDCG@k from the 1-based ranks of the relevant chunks."""
    if not ranks:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks if rank <= k)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(ranks), k)))
    return dcg / ideal


def rank_metrics(
    item: GoldenItem, ranked_chunks: Sequence[Chunk], ks: Sequence[int] = RECALL_KS
) -> dict[str, float]:
    """Recall@k, MRR and nDCG@10 on text hits, plus page-overlap variants reported apart."""
    if item.type != "answerable":
        return {
            **_first_hit_metrics([], ks),
            f"ndcg@{NDCG_K}": 0.0,
            **_first_hit_metrics([], ks, "page_"),
        }
    text_ranks = [r for r, c in enumerate(ranked_chunks, 1) if is_text_hit(item, c)]
    page_ranks = [
        r for r, c in enumerate(ranked_chunks, 1) if is_retrieval_hit(item, c, page_overlap=True)
    ]
    return {
        **_first_hit_metrics(text_ranks, ks),
        f"ndcg@{NDCG_K}": ndcg(text_ranks),
        **_first_hit_metrics(page_ranks, ks, "page_"),
    }


def cross_candidate_metrics(
    item: GoldenItem, ranked_chunks: Sequence[Chunk], ks: Sequence[int] = RECALL_KS
) -> dict[str, float]:
    """Retrieval over all candidates at once: is the right candidate's chunk found?

    `ranked_chunks` mixes every candidate's chunks. A hit needs the key excerpt in a chunk
    of the item's own candidate; `foreign_top{k}` is the share of the top-k chunks that
    belong to other candidates, a measure of cross-candidate leakage.
    """
    if item.type != "answerable":
        return {}
    ranks = [
        r
        for r, c in enumerate(ranked_chunks, 1)
        if c.candidate == item.candidate and is_text_hit(item, c)
    ]
    metrics = _first_hit_metrics(ranks, ks, "cross_")
    top = ranked_chunks[:5]
    metrics["own_candidate_top1"] = float(bool(top) and top[0].candidate == item.candidate)
    metrics["foreign_top5"] = (
        sum(c.candidate != item.candidate for c in top) / len(top) if top else 0.0
    )
    return metrics


def comparator_path_metrics(
    item: GoldenItem, pool: Sequence[Chunk], context_k: int, retry_k: int
) -> dict[str, float]:
    """Whether the comparator's retrieval pool puts the golden chunk where the model reads it.

    `in_first_context` is the chunks of the first attempt, `in_both_contexts` the first and
    retry attempts, `in_pool` anywhere in the reranked pool.
    """
    ranks = [r for r, c in enumerate(pool, 1) if is_text_hit(item, c)]
    first = min(ranks) if ranks else None
    return {
        "in_first_context": float(first is not None and first <= context_k),
        "in_both_contexts": float(first is not None and first <= context_k + retry_k),
        "in_pool": float(first is not None),
        "pool_mrr": 1.0 / first if first else 0.0,
    }


def mean_by_group(
    rows: Iterable[Mapping[str, Any]], group_key: str, value_keys: Sequence[str]
) -> list[dict[str, Any]]:
    """Average ``value_keys`` per distinct ``group_key``, keeping a ``count`` per group."""
    grouped: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[group_key]].append(row)
    return [
        {
            group_key: group,
            "count": len(members),
            **{key: sum(float(m[key]) for m in members) / len(members) for key in value_keys},
        }
        for group, members in sorted(grouped.items())
    ]


def covered_candidates(answer: Answer) -> list[str]:
    """Candidates whose chunks back at least one verified statement of the answer."""
    cited = {
        citation.chunk_id
        for statement in answer.verified_statements
        for citation in statement.citations
    }
    return sorted({src.chunk.candidate for src in answer.sources if src.chunk.chunk_id in cited})


def coverage_summary(covered: Iterable[str], expected: Iterable[str]) -> dict[str, Any]:
    covered_set, expected_set = set(covered), set(expected)
    hits = covered_set & expected_set
    return {
        "covered": sorted(covered_set),
        "expected": sorted(expected_set),
        "missing": sorted(expected_set - covered_set),
        "unexpected": sorted(covered_set - expected_set),
        "coverage": len(hits) / len(expected_set) if expected_set else 0.0,
    }
