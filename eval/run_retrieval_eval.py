import json
import logging
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

from democracia.indexing.embed import Embedder
from democracia.indexing.pipeline import run_indexing
from democracia.retrieval.rerank import Reranker
from democracia.retrieval.search import search
from democracia.settings import PROJECT_ROOT, settings
from democracia.textutils import normalize

logger = logging.getLogger(__name__)


def load_golden_set() -> list[dict]:
    golden_file = PROJECT_ROOT / "eval" / "golden_set.jsonl"
    data = []
    with open(golden_file) as f:
        for line in f:
            data.append(json.loads(line))
    return data


def evaluate_query(query_data: dict, results: list, k_list: tuple[int, ...] = (3, 5, 10)) -> dict:
    metrics = {f"recall@{k}": 0.0 for k in k_list}
    metrics["mrr"] = 0.0

    best_score = max([c.rerank_score for c in results if c.rerank_score is not None] + [0.0])
    metrics["best_rerank_score"] = best_score

    if query_data["tipo"] == "nao_aborda":
        return metrics

    expected_pages = set(query_data.get("paginas_esperadas", []))
    expected_text = normalize(query_data.get("trecho_chave", ""))
    first_hit_rank = None

    for rank, res in enumerate(results, start=1):
        chunk = res.chunk
        is_hit = (
            chunk.start_page in expected_pages
            or chunk.end_page in expected_pages
            or (
                bool(expected_text)
                and len(expected_text) > 10
                and expected_text in normalize(chunk.text)
            )
        )

        if is_hit:
            if first_hit_rank is None:
                first_hit_rank = rank
                metrics["mrr"] = 1.0 / rank

            for k in k_list:
                if rank <= k:
                    metrics[f"recall@{k}"] = 1.0

    return metrics


def run_evaluation() -> None:
    golden_set = load_golden_set()
    candidates = sorted({q["candidato"] for q in golden_set if q["candidato"]})

    target_tokens_list = [250, 350, 500]
    modes = [
        {"name": "dense", "use_dense": True, "use_bm25": False, "use_rerank": False},
        {"name": "bm25", "use_dense": False, "use_bm25": True, "use_rerank": False},
        {"name": "hybrid", "use_dense": True, "use_bm25": True, "use_rerank": False},
        {"name": "hybrid+rerank", "use_dense": True, "use_bm25": True, "use_rerank": True},
    ]

    results_records = []
    gate_calibration_data = []

    original_target_tokens = settings.chunk_target_tokens
    original_max_tokens = settings.chunk_max_tokens

    embedder = Embedder(settings.embed_model, fp16=True)
    reranker = Reranker(settings.rerank_model, fp16=True)

    try:
        for tokens in target_tokens_list:
            settings.chunk_target_tokens = tokens
            settings.chunk_max_tokens = tokens + 100

            eval_index_dir = PROJECT_ROOT / "data" / "index" / f"eval_{tokens}"
            eval_index_dir.mkdir(parents=True, exist_ok=True)
            type(settings).index_dir = property(lambda self, d=eval_index_dir: d)  # type: ignore[assignment]

            for cand in candidates:
                run_indexing(cand, rebuild=True, embedder=embedder)

            for mode in modes:
                mode_metrics: dict[str, list[float]] = defaultdict(list)

                for query in tqdm(golden_set, desc=f"{tokens}tok/{mode['name']}"):
                    target_candidates = [query["candidato"]] if query["candidato"] else candidates

                    res_dict = search(
                        query=query["pergunta"],
                        candidates=target_candidates,
                        top_k_per_candidate=10,
                        use_dense=bool(mode["use_dense"]),
                        use_bm25=bool(mode["use_bm25"]),
                        use_rerank=bool(mode["use_rerank"]),
                        embedder=embedder,
                        reranker=reranker,
                    )

                    flat_results = [chunk for chunks in res_dict.values() for chunk in chunks]

                    if mode["use_rerank"]:
                        flat_results.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
                    elif mode["use_dense"] and mode["use_bm25"]:
                        flat_results.sort(key=lambda x: x.rrf_score or 0.0, reverse=True)
                    elif mode["use_dense"]:
                        flat_results.sort(key=lambda x: x.dense_score or 0.0, reverse=True)
                    else:
                        flat_results.sort(key=lambda x: x.bm25_score or 0.0, reverse=True)

                    metrics = evaluate_query(query, flat_results)

                    if query["tipo"] == "resposta":
                        mode_metrics["recall@3"].append(metrics["recall@3"])
                        mode_metrics["recall@5"].append(metrics["recall@5"])
                        mode_metrics["recall@10"].append(metrics["recall@10"])
                        mode_metrics["mrr"].append(metrics["mrr"])

                    if mode["name"] == "hybrid+rerank":
                        gate_calibration_data.append(
                            {
                                "tokens": tokens,
                                "query_id": query["id"],
                                "tipo": query["tipo"],
                                "best_rerank_score": metrics.get("best_rerank_score", 0.0),
                            }
                        )

                if mode_metrics["recall@5"]:
                    n_items = len(mode_metrics["recall@5"])
                    results_records.append(
                        {
                            "Tokens": tokens,
                            "Mode": mode["name"],
                            "Recall@3": sum(mode_metrics["recall@3"]) / n_items,
                            "Recall@5": sum(mode_metrics["recall@5"]) / n_items,
                            "Recall@10": sum(mode_metrics["recall@10"]) / n_items,
                            "MRR": sum(mode_metrics["mrr"]) / n_items,
                        }
                    )
    finally:
        embedder.unload()
        reranker.unload()
        type(settings).index_dir = property(lambda self: PROJECT_ROOT / "data" / "index")  # type: ignore[assignment]
        settings.chunk_target_tokens = original_target_tokens
        settings.chunk_max_tokens = original_max_tokens

    df = pd.DataFrame(results_records)
    report_md = "# Retrieval Evaluation Report\n\n## Performance Metrics\n\n"
    report_md += df.to_markdown(index=False)
    report_md += "\n\n## Gate Calibration (hybrid+rerank)\n\n"

    gate_df = pd.DataFrame(gate_calibration_data)
    best_config = df.sort_values(by=["Recall@5", "MRR"], ascending=False).iloc[0]
    best_tokens = best_config["Tokens"]
    report_md += (
        f"\n**Winning Configuration:** {best_config['Mode']} with {best_tokens} tokens "
        f"(Recall@5: {best_config['Recall@5']:.3f}, MRR: {best_config['MRR']:.3f})\n\n"
    )

    best_gate_data = gate_df[gate_df["tokens"] == best_tokens]
    best_f1 = 0.0
    best_thresh = 0.0
    thresholds = [i / 100.0 for i in range(-500, 500, 5)]

    for thresh in thresholds:
        tp = sum(
            (best_gate_data["tipo"] == "resposta") & (best_gate_data["best_rerank_score"] >= thresh)
        )
        fp = sum(
            (best_gate_data["tipo"] == "nao_aborda")
            & (best_gate_data["best_rerank_score"] >= thresh)
        )
        fn = sum(
            (best_gate_data["tipo"] == "resposta") & (best_gate_data["best_rerank_score"] < thresh)
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    report_md += f"**Optimal Gate Threshold:** {best_thresh} (F1 Score: {best_f1:.3f})\n"

    reports_dir = PROJECT_ROOT / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "retrieval_evaluation.md"
    report_file.write_text(report_md)


if __name__ == "__main__":
    run_evaluation()
