from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from democracia.evaluation.golden_set import GoldenItem
from democracia.schemas import Answer, Chunk
from democracia.textutils import normalize

RECALL_KS = (3, 5, 10)


def is_retrieval_hit(item: GoldenItem, chunk: Chunk) -> bool:
    """A chunk is a hit when it overlaps the expected pages or contains the key excerpt."""
    if item.expected_pages is not None:
        start, end = item.expected_pages
        if chunk.start_page <= end and chunk.end_page >= start:
            return True
    if item.key_excerpt:
        return normalize(item.key_excerpt) in normalize(chunk.text)
    return False


def rank_metrics(
    item: GoldenItem, ranked_chunks: Sequence[Chunk], ks: Sequence[int] = RECALL_KS
) -> dict[str, float]:
    metrics = {f"recall@{k}": 0.0 for k in ks}
    metrics["mrr"] = 0.0
    if item.type != "answerable":
        return metrics
    for rank, chunk in enumerate(ranked_chunks, start=1):
        if is_retrieval_hit(item, chunk):
            metrics["mrr"] = 1.0 / rank
            for k in ks:
                if rank <= k:
                    metrics[f"recall@{k}"] = 1.0
            break
    return metrics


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
