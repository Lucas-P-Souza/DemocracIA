from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from rich.console import Console
from rich.table import Table
from run_metadata import format_run_metadata

from democracia.generation.llm_client import FakeLLMClient, LLMClient, get_llm_client
from democracia.generation.pipeline import answer
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.schemas import GeneratedAnswer
from democracia.settings import PROJECT_ROOT, settings

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
console = Console()

T = TypeVar("T", bound=BaseModel)

TARGETS = {
    "valid_citation_rate": (">=", 0.85),
    "correct_abstention_rate": (">=", 0.80),
    "false_abstention_rate": ("<=", 0.15),
}


class ParseTrackingClient:
    """Delegating client that counts responses failing GeneratedAnswer validation."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.calls = 0
        self.invalid_json = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        schema: type[T] | None = None,
        temperature: float = 0.0,
    ) -> str:
        raw = self.inner.generate(messages, schema=schema, temperature=temperature)
        self.calls += 1
        try:
            GeneratedAnswer.model_validate_json(raw)
        except (ValidationError, json.JSONDecodeError):
            self.invalid_json += 1
        return raw


def load_eval_questions(golden_set_path: Path) -> list[dict[str, Any]]:
    with open(golden_set_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [q for q in rows if q.get("tipo") in ("resposta", "nao_aborda")]


def run_evaluation(questions: list[dict[str, Any]], client: ParseTrackingClient) -> dict[str, Any]:
    embedder = Embedder(settings.embed_model, device="cpu", fp16=False)
    reranker = Reranker(settings.rerank_model, device="cuda", fp16=True)

    latencies: list[float] = []
    discard_totals: Counter[str] = Counter()
    kept_statements = 0
    answerable_total = answerable_abstained = 0
    trap_total = trap_abstained = 0
    details: list[dict[str, Any]] = []

    try:
        for item in questions:
            t0 = time.perf_counter()
            ans = answer(
                question=item["pergunta"],
                candidates=[item["candidato"]],
                client=client,
                embedder=embedder,
                reranker=reranker,
            )
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)

            discard_totals.update(ans.discard_reasons)
            if item["tipo"] == "resposta":
                answerable_total += 1
                answerable_abstained += ans.abstain
                kept_statements += len(ans.verified_statements)
            else:
                trap_total += 1
                trap_abstained += ans.abstain

            details.append(
                {
                    "id": item["id"],
                    "type": item["tipo"],
                    "candidate": item["candidato"],
                    "question": item["pergunta"],
                    "abstain": ans.abstain,
                    "abstain_reason": ans.abstain_reason,
                    "statements": [s.text for s in ans.verified_statements],
                    "discard_reasons": ans.discard_reasons,
                    "latency_seconds": round(elapsed, 3),
                }
            )
    finally:
        embedder.unload()
        reranker.unload()

    answerable_discards = [d["discard_reasons"] for d in details if d["type"] == "resposta"]
    generated_statements = kept_statements + sum(sum(r.values()) for r in answerable_discards)
    unverified = sum(r.get("unverified_citation", 0) for r in answerable_discards)

    return {
        "answerable_total": answerable_total,
        "trap_total": trap_total,
        "generated_statements": generated_statements,
        "kept_statements": kept_statements,
        "valid_citation_rate": (
            (generated_statements - unverified) / generated_statements
            if generated_statements
            else 0.0
        ),
        "correct_abstention_rate": trap_abstained / trap_total if trap_total else 0.0,
        "false_abstention_rate": (
            answerable_abstained / answerable_total if answerable_total else 0.0
        ),
        "discard_reasons": dict(discard_totals),
        "llm_calls": client.calls,
        "invalid_json_responses": client.invalid_json,
        "median_latency_seconds": statistics.median(latencies) if latencies else 0.0,
        "p90_latency_seconds": (
            statistics.quantiles(latencies, n=10)[-1] if len(latencies) > 1 else 0.0
        ),
        "details": details,
    }


def _status(metric: str, value: float) -> str:
    op, target = TARGETS[metric]
    ok = value >= target if op == ">=" else value <= target
    return "PASS" if ok else "FAIL"


def write_reports(metrics: dict[str, Any], model: str, report_dir: Path) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    md_path = report_dir / f"generation_evaluation_{slug}.md"
    json_path = report_dir / f"generation_details_{slug}.json"

    metadata = format_run_metadata(
        {
            "Model": model,
            "Provider": settings.llm_provider,
            "Gate threshold": settings.gate_threshold,
            "Topic drift threshold": settings.topic_drift_threshold,
            "Rerank top k per candidate": settings.rerank_top_k_per_candidate,
            "Ollama context window": settings.ollama_num_ctx,
            "Questions": (
                f"{metrics['answerable_total']} answerable, {metrics['trap_total']} traps"
            ),
        }
    )

    rows = [
        ("Valid citation rate", "valid_citation_rate", "≥ 85%"),
        ("Correct abstention on traps", "correct_abstention_rate", "≥ 80%"),
        ("False abstention on answerable", "false_abstention_rate", "≤ 15%"),
    ]
    table = "\n".join(
        f"| {label} | {target} | {metrics[key] * 100:.1f}% | {_status(key, metrics[key])} |"
        for label, key, target in rows
    )
    discards = "\n".join(
        f"| {reason} | {count} |" for reason, count in sorted(metrics["discard_reasons"].items())
    )

    md = (
        "# Generation Evaluation Report\n\n"
        f"{metadata}\n"
        "## Guardrail Metrics\n\n"
        "| Metric | Target | Result | Status |\n|---|---|---|---|\n"
        f"{table}\n\n"
        "Valid citation rate is computed over statements generated for answerable questions, "
        "before topic drift, attribution and deduplication filters.\n\n"
        "## Statement Discards (all questions)\n\n"
        f"| Reason | Count |\n|---|---|\n{discards}\n\n"
        "## Runtime\n\n"
        f"- Statements kept on answerable questions: {metrics['kept_statements']} "
        f"of {metrics['generated_statements']} generated\n"
        f"- LLM calls: {metrics['llm_calls']} "
        f"({metrics['invalid_json_responses']} invalid JSON responses)\n"
        f"- Median latency: {metrics['median_latency_seconds']:.2f}s | "
        f"p90: {metrics['p90_latency_seconds']:.2f}s\n"
    )
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(
        json.dumps(metrics["details"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generation and citation guardrails.")
    parser.add_argument("--model", default=settings.llm_model, help="LLM model name.")
    parser.add_argument("--gate-threshold", type=float, help="Override the configured gate.")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "eval" / "reports")
    parser.add_argument("--mock", action="store_true", help="Use FakeLLMClient for a smoke run.")
    args = parser.parse_args()

    if args.gate_threshold is not None:
        settings.gate_threshold = args.gate_threshold

    inner: LLMClient = (
        FakeLLMClient(synthesize_from_context=True)
        if args.mock
        else get_llm_client(component="chatbot", model=args.model)
    )
    model_label = "mock" if args.mock else args.model
    client = ParseTrackingClient(inner)

    questions = load_eval_questions(PROJECT_ROOT / "eval" / "golden_set.jsonl")
    console.print(
        f"Evaluating {len(questions)} questions with {model_label} (gate {settings.gate_threshold})"
    )
    metrics = run_evaluation(questions, client)

    table = Table(title=f"Generation guardrails - {model_label}")
    table.add_column("Metric")
    table.add_column("Result", justify="right")
    for key in TARGETS:
        table.add_row(key, f"{metrics[key] * 100:.1f}%")
    table.add_row("invalid_json_responses", str(metrics["invalid_json_responses"]))
    table.add_row("median_latency_seconds", f"{metrics['median_latency_seconds']:.2f}")
    console.print(table)

    report_path = write_reports(metrics, model_label, args.report_dir)
    console.print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
