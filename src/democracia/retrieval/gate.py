def passes_gate(best_rerank_score: float | None, threshold: float) -> bool:
    if best_rerank_score is None:
        return False
    return best_rerank_score >= threshold
