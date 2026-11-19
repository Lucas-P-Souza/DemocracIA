import argparse
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from run_metadata import format_run_metadata
from tqdm import tqdm

from democracia.candidates import load_candidates
from democracia.comparator.build import load_comparator_themes
from democracia.comparator.extraction import retrieval_queries, topic_anchor
from democracia.evaluation.golden_set import GoldenItem, load_golden_set
from democracia.evaluation.metrics import (
    comparator_path_metrics,
    cross_candidate_metrics,
    mean_by_group,
    rank_metrics,
)
from democracia.indexing.embed import Embedder
from democracia.indexing.pipeline import run_indexing
from democracia.retrieval.gate import calibrate_gate, calibrate_gate_holdout, evaluate_gate
from democracia.retrieval.rerank import Reranker
from democracia.retrieval.search import multi_query_search, search
from democracia.schemas import RetrievedChunk
from democracia.settings import PROJECT_ROOT, settings

DEFAULT_GOLDEN_SET = PROJECT_ROOT / "eval" / "golden_set_v2.jsonl"
EVALUATED_TYPES = ("answerable", "not_addressed")
RANK_METRICS = ("recall@3", "recall@5", "recall@10", "mrr")
PAGE_METRICS = ("page_recall@5", "page_mrr")
CROSS_METRICS = ("cross_recall@5", "cross_mrr", "own_candidate_top1", "foreign_top5")
COMPARATOR_METRICS = ("in_first_context", "in_both_contexts", "in_pool", "pool_mrr")
REPORT_GATE_GRID = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
PERFORMANCE_COLUMNS = ["Tokens", "Mode", "Recall@3", "Recall@5", "Recall@10", "MRR", "nDCG@10"]
CROSS_COLUMNS = [
    "Tokens",
    "Mode",
    "Page Recall@5",
    "Cross Recall@5",
    "Cross MRR",
    "Own-candidate top1",
    "Foreign share top5",
]
MODES = (
    {"name": "dense", "use_dense": True, "use_bm25": False, "use_rerank": False},
    {"name": "bm25", "use_dense": False, "use_bm25": True, "use_rerank": False},
    {"name": "hybrid", "use_dense": True, "use_bm25": True, "use_rerank": False},
    {"name": "hybrid+rerank", "use_dense": True, "use_bm25": True, "use_rerank": True},
)
SCORE_FIELD_BY_MODE = {
    "dense": "dense_score",
    "bm25": "bm25_score",
    "hybrid": "rrf_score",
    "hybrid+rerank": "rerank_score",
}


def evaluate_query(item: GoldenItem, results: Sequence[RetrievedChunk]) -> dict[str, float]:
    metrics = rank_metrics(item, [res.chunk for res in results])
    metrics["best_rerank_score"] = max(
        [res.rerank_score for res in results if res.rerank_score is not None] + [0.0]
    )
    return metrics


@contextmanager
def isolated_index(chunk_tokens: int) -> Iterator[None]:
    original_target = settings.chunk_target_tokens
    original_max = settings.chunk_max_tokens
    eval_index_dir = PROJECT_ROOT / "data" / "index" / f"eval_{chunk_tokens}"
    eval_index_dir.mkdir(parents=True, exist_ok=True)
    settings.chunk_target_tokens = chunk_tokens
    settings.chunk_max_tokens = chunk_tokens + 100
    type(settings).index_dir = property(lambda self: eval_index_dir)  # type: ignore[assignment]
    try:
        yield
    finally:
        type(settings).index_dir = property(lambda self: PROJECT_ROOT / "data" / "index")  # type: ignore[assignment]
        settings.chunk_target_tokens = original_target
        settings.chunk_max_tokens = original_max


def evaluate_modes(
    golden_set: list[GoldenItem],
    embedder: Embedder,
    reranker: Reranker,
    label: int,
    all_candidates: list[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    records: list[dict] = []
    gate_rows: list[dict] = []
    query_rows: list[dict] = []

    for mode in MODES:
        mode_metrics: dict[str, list[float]] = defaultdict(list)
        score_field = SCORE_FIELD_BY_MODE[str(mode["name"])]

        for item in tqdm(golden_set, desc=f"{label}tok/{mode['name']}"):
            res_dict = search(
                query=item.question,
                candidates=[item.candidate] if item.candidate else None,
                top_k_per_candidate=10,
                use_dense=bool(mode["use_dense"]),
                use_bm25=bool(mode["use_bm25"]),
                use_rerank=bool(mode["use_rerank"]),
                embedder=embedder,
                reranker=reranker,
            )
            flat_results = [chunk for chunks in res_dict.values() for chunk in chunks]
            flat_results.sort(key=lambda x: getattr(x, score_field) or 0.0, reverse=True)
            metrics = evaluate_query(item, flat_results)

            if item.type == "answerable":
                cross_results = search(
                    query=item.question,
                    candidates=all_candidates,
                    top_k_per_candidate=10,
                    use_dense=bool(mode["use_dense"]),
                    use_bm25=bool(mode["use_bm25"]),
                    use_rerank=bool(mode["use_rerank"]),
                    embedder=embedder,
                    reranker=reranker,
                )
                merged = [chunk for chunks in cross_results.values() for chunk in chunks]
                merged.sort(key=lambda x: getattr(x, score_field) or 0.0, reverse=True)
                metrics |= cross_candidate_metrics(item, [res.chunk for res in merged])
                for key in (*RANK_METRICS, "ndcg@10", *PAGE_METRICS, *CROSS_METRICS):
                    mode_metrics[key].append(metrics[key])

            query_rows.append(
                {
                    "Tokens": label,
                    "Mode": mode["name"],
                    "id": item.id,
                    "candidate": item.candidate,
                    "type": item.type,
                    **metrics,
                }
            )
            if mode["use_rerank"]:
                gate_rows.append(
                    {
                        "id": item.id,
                        "candidate": item.candidate,
                        "type": item.type,
                        "best_rerank_score": metrics["best_rerank_score"],
                    }
                )

        n_items = len(mode_metrics["recall@5"])
        records.append(
            {
                "Tokens": label,
                "Mode": mode["name"],
                "Recall@3": sum(mode_metrics["recall@3"]) / n_items,
                "Recall@5": sum(mode_metrics["recall@5"]) / n_items,
                "Recall@10": sum(mode_metrics["recall@10"]) / n_items,
                "MRR": sum(mode_metrics["mrr"]) / n_items,
                "nDCG@10": sum(mode_metrics["ndcg@10"]) / n_items,
                "Page Recall@5": sum(mode_metrics["page_recall@5"]) / n_items,
                "Cross Recall@5": sum(mode_metrics["cross_recall@5"]) / n_items,
                "Cross MRR": sum(mode_metrics["cross_mrr"]) / n_items,
                "Own-candidate top1": sum(mode_metrics["own_candidate_top1"]) / n_items,
                "Foreign share top5": sum(mode_metrics["foreign_top5"]) / n_items,
            }
        )

    return records, gate_rows, query_rows


def evaluate_comparator_path(
    golden_set: list[GoldenItem], embedder: Embedder, reranker: Reranker
) -> list[dict]:
    """Run the comparator's multi-query retrieval for each answerable item's theme and candidate.

    Reports whether the golden chunk lands in the chunks the comparator model actually reads,
    which the chat-style single-query retrieval above does not exercise.
    """
    themes = {t["id"]: t for t in load_comparator_themes()}
    rows: list[dict] = []
    for item in tqdm(golden_set, desc="comparator path"):
        theme = themes.get(item.theme)
        if item.type != "answerable" or theme is None or not item.candidate:
            continue
        queries = retrieval_queries(theme)
        embeddings = [embedder.encode_query(q).tolist() for q in queries]
        pool = multi_query_search(
            queries,
            embeddings,
            rerank_query=topic_anchor(theme),
            candidate=item.candidate,
            reranker=reranker,
        )
        metrics = comparator_path_metrics(
            item,
            [res.chunk for res in pool],
            settings.comparator_context_k,
            settings.comparator_retry_context_k,
        )
        rows.append({"id": item.id, "candidate": item.candidate, "theme": item.theme, **metrics})
    return rows


def select_best_configuration(df: pd.DataFrame) -> pd.Series:
    """Best row by Recall@5, then MRR, then nDCG@10.

    Recall@5 saturates near 1.0 across configurations, so ranking quality breaks the tie.
    """
    ranked = df.assign(_recall5=df["Recall@5"].round(3)).sort_values(
        by=["_recall5", "MRR", "nDCG@10"], ascending=False, kind="stable"
    )
    return ranked.iloc[0]


def build_comparator_path_section(rows: list[dict]) -> str:
    if not rows:
        return "No answerable item matches a comparator theme.\n"
    overall = {key: sum(r[key] for r in rows) / len(rows) for key in COMPARATOR_METRICS}
    table = pd.DataFrame(
        [
            {
                "Candidate": r["candidate"],
                "Items": r["count"],
                **{k: r[k] for k in COMPARATOR_METRICS},
            }
            for r in mean_by_group(rows, "candidate", COMPARATOR_METRICS)
        ]
    )
    summary = ", ".join(f"{key} {value:.3f}" for key, value in overall.items())
    return f"Items: {len(rows)} | {summary}\n\n{table.to_markdown(index=False, floatfmt='.3f')}\n"


def build_holdout_table(answerable: list[float], traps: list[float]) -> str:
    if len(answerable) < 2 or len(traps) < 2:
        return "Skipped: held-out calibration needs at least two queries per class."
    folds = calibrate_gate_holdout(answerable, traps, settings.seed)
    table = pd.DataFrame(
        [
            {
                "Fold": index,
                "Threshold (calibrated on half)": round(f.calibration.threshold, 4),
                "Balanced accuracy (calibration half)": round(f.calibration.balanced_accuracy, 3),
                "Balanced accuracy (held-out half)": round(f.held_out.balanced_accuracy, 3),
            }
            for index, f in enumerate(folds, start=1)
        ]
    )
    return table.to_markdown(index=False)


def build_gate_section(gate_rows: list[dict]) -> str:
    answerable = [r["best_rerank_score"] for r in gate_rows if r["type"] == "answerable"]
    traps = [r["best_rerank_score"] for r in gate_rows if r["type"] == "not_addressed"]
    best = calibrate_gate(answerable, traps)
    current = evaluate_gate(answerable, traps, settings.gate_threshold)

    grid = sorted({*REPORT_GATE_GRID, settings.gate_threshold, best.threshold})
    sweep = pd.DataFrame(
        [
            {
                "Threshold": round(p.threshold, 4),
                "Answerable passed": round(p.answerable_pass_rate, 3),
                "Traps blocked": round(p.trap_block_rate, 3),
                "Balanced accuracy": round(p.balanced_accuracy, 3),
            }
            for p in (evaluate_gate(answerable, traps, t) for t in grid)
        ]
    )
    scores = pd.DataFrame(gate_rows).sort_values("best_rerank_score", ascending=False)

    return (
        f"Answerable queries: {len(answerable)} | Trap queries: {len(traps)}\n\n"
        f"**Calibrated threshold (in-sample, optimistic):** {best.threshold:.4f} "
        f"(balanced accuracy {best.balanced_accuracy:.3f}, "
        f"answerable passed {best.answerable_pass_rate:.3f}, "
        f"traps blocked {best.trap_block_rate:.3f})\n\n"
        f"**Configured threshold:** {settings.gate_threshold} "
        f"(balanced accuracy {current.balanced_accuracy:.3f}, "
        f"answerable passed {current.answerable_pass_rate:.3f}, "
        f"traps blocked {current.trap_block_rate:.3f})\n\n"
        "### Held-out check\n\n"
        f"{build_holdout_table(answerable, traps)}\n\n"
        "### Threshold sweep\n\n"
        f"{sweep.to_markdown(index=False)}\n\n"
        "### Best reranker score per query\n\n"
        f"{scores.to_markdown(index=False, floatfmt='.4f')}\n"
    )


def build_candidate_section(query_rows: list[dict], tokens: int, mode: str) -> str:
    """Per-candidate ranking metrics for ``mode``; trap scores always come from the reranker."""
    sized = [r for r in query_rows if r["Tokens"] == tokens]
    answerable = {
        r["candidate"]: r
        for r in mean_by_group(
            (r for r in sized if r["Mode"] == mode and r["type"] == "answerable"),
            "candidate",
            RANK_METRICS,
        )
    }
    traps = {
        r["candidate"]: r
        for r in mean_by_group(
            (r for r in sized if r["Mode"] == "hybrid+rerank" and r["type"] == "not_addressed"),
            "candidate",
            ("best_rerank_score",),
        )
    }
    table = pd.DataFrame(
        [
            {
                "Candidate": candidate,
                "Answerable": answerable.get(candidate, {}).get("count", 0),
                "Recall@3": answerable.get(candidate, {}).get("recall@3"),
                "Recall@5": answerable.get(candidate, {}).get("recall@5"),
                "Recall@10": answerable.get(candidate, {}).get("recall@10"),
                "MRR": answerable.get(candidate, {}).get("mrr"),
                "Traps": traps.get(candidate, {}).get("count", 0),
                "Mean trap rerank score": traps.get(candidate, {}).get("best_rerank_score"),
            }
            for candidate in sorted({*answerable, *traps})
        ]
    )
    return f"{table.to_markdown(index=False, floatfmt='.3f')}\n"


def run_evaluation(chunk_sizes: list[int] | None, golden_file: Path, report_file: Path) -> None:
    golden_set = load_golden_set(golden_file, types=EVALUATED_TYPES)
    candidates = sorted({item.candidate for item in golden_set if item.candidate})
    searchable = candidates if chunk_sizes else [c.slug for c in load_candidates()]

    embedder = Embedder(settings.embed_model, fp16=True)
    reranker = Reranker(settings.rerank_model, fp16=True)

    records: list[dict] = []
    query_rows: list[dict] = []
    gate_rows_by_size: dict[int, list[dict]] = {}
    comparator_rows_by_size: dict[int, list[dict]] = {}
    try:
        sizes = chunk_sizes or [settings.chunk_target_tokens]
        for tokens in sizes:
            if chunk_sizes:
                with isolated_index(tokens):
                    for cand in candidates:
                        run_indexing(cand, rebuild=True, embedder=embedder)
                    size_records, gate_rows, size_rows = evaluate_modes(
                        golden_set, embedder, reranker, tokens, searchable
                    )
                    comparator_rows_by_size[tokens] = evaluate_comparator_path(
                        golden_set, embedder, reranker
                    )
            else:
                size_records, gate_rows, size_rows = evaluate_modes(
                    golden_set, embedder, reranker, tokens, searchable
                )
                comparator_rows_by_size[tokens] = evaluate_comparator_path(
                    golden_set, embedder, reranker
                )
            records.extend(size_records)
            query_rows.extend(size_rows)
            gate_rows_by_size[tokens] = gate_rows
    finally:
        embedder.unload()
        reranker.unload()

    df = pd.DataFrame(records)
    best_config = select_best_configuration(df)
    best_tokens = int(best_config["Tokens"])
    best_mode = str(best_config["Mode"])

    metadata = format_run_metadata(
        {
            "Index": "isolated rebuild per chunk size" if chunk_sizes else "production",
            "Golden set": golden_file.name,
            "Candidates": ", ".join(candidates),
            "Embedding model": f"{settings.embed_model} ({embedder.device})",
            "Reranker model": f"{settings.rerank_model} ({reranker.device})",
            "Retrieve k per candidate": settings.retrieve_k_per_candidate,
            "RRF k": settings.rrf_k,
        }
    )
    report_md = (
        "# Retrieval Evaluation Report\n\n"
        f"{metadata}\n"
        "## Performance Metrics\n\n"
        "Hits require the golden key excerpt in a retrieved chunk of the item's candidate; "
        "page-overlap hits are reported apart as Page Recall@5.\n\n"
        f"{df[PERFORMANCE_COLUMNS].to_markdown(index=False, floatfmt='.3f')}\n\n"
        f"**Best configuration:** {best_mode} with {best_tokens} tokens "
        f"(Recall@5: {best_config['Recall@5']:.3f}, MRR: {best_config['MRR']:.3f}, "
        f"nDCG@10: {best_config['nDCG@10']:.3f}; ties on Recall@5 go to MRR, then nDCG@10)\n\n"
        "## Cross-Candidate Retrieval\n\n"
        "Retrieval runs over every candidate at once; a hit needs the right candidate's chunk. "
        "Foreign share top5 is the fraction of the top five chunks from other candidates.\n\n"
        f"{df[CROSS_COLUMNS].to_markdown(index=False, floatfmt='.3f')}\n\n"
        f"## Comparator Retrieval Path ({best_tokens} tokens)\n\n"
        "Multi-query theme retrieval as the comparator runs it: in_first_context is the first "
        "attempt's chunks, in_both_contexts adds the retry's.\n\n"
        f"{build_comparator_path_section(comparator_rows_by_size[best_tokens])}\n"
        f"## Per-Candidate Breakdown ({best_mode}, {best_tokens} tokens)\n\n"
        f"{build_candidate_section(query_rows, best_tokens, best_mode)}\n"
        f"## Gate Calibration (hybrid+rerank, {best_tokens} tokens)\n\n"
        f"{build_gate_section(gate_rows_by_size[best_tokens])}"
    )

    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(report_md, encoding="utf-8")
    print(f"Report saved to {report_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and calibrate the gate.")
    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        help="Rebuild isolated indexes with these chunk sizes. Defaults to the production index.",
    )
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "reports" / "retrieval_evaluation.md",
    )
    args = parser.parse_args()
    run_evaluation(args.chunk_sizes, args.golden_set, args.output)


if __name__ == "__main__":
    main()
