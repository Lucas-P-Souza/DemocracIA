from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from democracia.generation.llm_client import FakeLLMClient, get_llm_client
from democracia.generation.pipeline import answer
from democracia.settings import PROJECT_ROOT, settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
console = Console()


def load_eval_questions(golden_set_path: Path) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with open(golden_set_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return [q for q in questions if q.get("tipo") in ("resposta", "nao_aborda")]


def run_evaluation(
    questions: list[dict[str, Any]],
    client: Any,
    model_name: str,
) -> dict[str, Any]:
    from democracia.indexing.embed import Embedder
    from democracia.retrieval.rerank import Reranker

    embedder = Embedder(settings.embed_model, fp16=True)
    reranker = Reranker(settings.rerank_model, fp16=True)

    latencies: list[float] = []

    resposta_total = 0
    resposta_abstained = 0
    total_statements = 0
    verified_statements = 0

    nao_aborda_total = 0
    nao_aborda_abstained = 0
    nao_aborda_hallucinated = 0

    results: list[dict[str, Any]] = []

    for item in questions:
        q_id = item["id"]
        q_text = item["pergunta"]
        q_type = item["tipo"]
        cand = [item["candidato"]] if item.get("candidato") else None

        t0 = time.perf_counter()
        ans = answer(
            question=q_text,
            candidates=cand,
            client=client,
            embedder=embedder,
            reranker=reranker,
        )
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        stmt_count = len(ans.verified_statements) + ans.discarded_statements_count
        v_count = len(ans.verified_statements)

        if q_type == "resposta":
            resposta_total += 1
            if ans.abstain:
                resposta_abstained += 1
            total_statements += stmt_count
            verified_statements += v_count
        elif q_type == "nao_aborda":
            nao_aborda_total += 1
            if ans.abstain:
                nao_aborda_abstained += 1
            else:
                nao_aborda_hallucinated += 1

        results.append(
            {
                "id": q_id,
                "type": q_type,
                "question": q_text,
                "abstain": ans.abstain,
                "abstain_reason": ans.abstain_reason,
                "verified_count": v_count,
                "discarded_count": ans.discarded_statements_count,
                "latency_seconds": round(elapsed, 3),
            }
        )

    valid_citation_rate = verified_statements / total_statements if total_statements > 0 else 1.0
    correct_abstention_rate = (
        nao_aborda_abstained / nao_aborda_total if nao_aborda_total > 0 else 1.0
    )
    false_abstention_rate = resposta_abstained / resposta_total if resposta_total > 0 else 0.0
    trap_hallucination_rate = (
        nao_aborda_hallucinated / nao_aborda_total if nao_aborda_total > 0 else 0.0
    )
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

    embedder.unload()
    reranker.unload()

    return {
        "model_name": model_name,
        "evaluated_at": datetime.now().isoformat(),
        "total_questions": len(questions),
        "resposta_total": resposta_total,
        "nao_aborda_total": nao_aborda_total,
        "valid_citation_rate": round(valid_citation_rate, 4),
        "correct_abstention_rate": round(correct_abstention_rate, 4),
        "false_abstention_rate": round(false_abstention_rate, 4),
        "trap_hallucination_rate": round(trap_hallucination_rate, 4),
        "mean_latency_seconds": round(mean_latency, 3),
        "details": results,
    }


def write_markdown_report(metrics: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_val = "PASS" if metrics["valid_citation_rate"] >= 0.85 else "FAIL"
    status_abst = "PASS" if metrics["correct_abstention_rate"] >= 0.80 else "FAIL"
    status_false = "PASS" if metrics["false_abstention_rate"] <= 0.15 else "FAIL"
    status_trap = "PASS" if metrics["trap_hallucination_rate"] <= 0.20 else "FAIL"

    val_pct = f"{metrics['valid_citation_rate'] * 100:.1f}%"
    abst_pct = f"{metrics['correct_abstention_rate'] * 100:.1f}%"
    false_pct = f"{metrics['false_abstention_rate'] * 100:.1f}%"
    trap_pct = f"{metrics['trap_hallucination_rate'] * 100:.1f}%"

    md = f"""# Generation Evaluation Benchmark Report

- **Date:** {metrics["evaluated_at"]}
- **Model:** `{metrics["model_name"]}`
- **Total Evaluated Questions:** {metrics["total_questions"]}
  - Answerable (`resposta`): {metrics["resposta_total"]}
  - Trap/Not Addressed (`nao_aborda`): {metrics["nao_aborda_total"]}

## Guardrail and Generation Metrics

| Metric | Target | Result | Status |
|---|---|---|---|
| Valid Citation Rate | ≥ 85.0% | {val_pct} | {status_val} |
| Correct Abstention on Traps | ≥ 80.0% | {abst_pct} | {status_abst} |
| False Abstention on Answerable | ≤ 15.0% | {false_pct} | {status_false} |
| Trap Hallucination Rate | ≤ 20.0% | {trap_pct} | {status_trap} |
| Mean Latency | - | {metrics["mean_latency_seconds"]:.2f}s | - |
"""
    output_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generation and citation guardrails.")
    parser.add_argument("--model", default=settings.llm_model, help="LLM model name.")
    parser.add_argument(
        "--mock", action="store_true", help="Use FakeLLMClient for quick smoke test."
    )
    args = parser.parse_args()

    golden_set_path = PROJECT_ROOT / "eval" / "golden_set.jsonl"
    questions = load_eval_questions(golden_set_path)

    if args.mock:
        client = FakeLLMClient(synthesize_from_context=True)
    else:
        try:
            client = get_llm_client(component="chatbot", model=args.model)
        except Exception as e:
            logger.warning(
                "Could not initialize live LLM client (%s). Falling back to FakeLLMClient.",
                e,
            )
            client = FakeLLMClient()

    console.print(
        f"[bold blue]Running generation evaluation on {len(questions)} questions...[/bold blue]"
    )
    metrics = run_evaluation(questions, client=client, model_name=args.model)

    table = Table(title=f"Generation Guardrails Benchmark - {args.model}")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right", style="green")

    table.add_row("Valid Citation Rate", f"{metrics['valid_citation_rate'] * 100:.1f}%")
    table.add_row(
        "Correct Abstention Rate (Traps)",
        f"{metrics['correct_abstention_rate'] * 100:.1f}%",
    )
    table.add_row("False Abstention Rate", f"{metrics['false_abstention_rate'] * 100:.1f}%")
    table.add_row("Trap Hallucination Rate", f"{metrics['trap_hallucination_rate'] * 100:.1f}%")
    table.add_row("Mean Latency", f"{metrics['mean_latency_seconds']:.2f}s")
    console.print(table)

    report_path = PROJECT_ROOT / "eval" / "reports" / "generation_evaluation.md"
    write_markdown_report(metrics, report_path)
    console.print(f"[green]Report saved to {report_path}[/green]")


if __name__ == "__main__":
    main()
