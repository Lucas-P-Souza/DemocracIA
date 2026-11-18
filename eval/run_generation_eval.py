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

from democracia.evaluation.golden_set import GoldenItem, load_golden_set
from democracia.evaluation.metrics import coverage_summary, covered_candidates
from democracia.generation.llm_client import FakeLLMClient, LLMClient, get_llm_client
from democracia.generation.pipeline import answer
from democracia.indexing.embed import Embedder
from democracia.retrieval.rerank import Reranker
from democracia.schemas import GeneratedAnswer
from democracia.settings import PROJECT_ROOT, settings

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
console = Console()

T = TypeVar("T", bound=BaseModel)

DEFAULT_GOLDEN_SET = PROJECT_ROOT / "eval" / "golden_set_v2.jsonl"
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


def load_eval_questions(golden_set_path: Path) -> tuple[list[GoldenItem], list[GoldenItem]]:
    """Split the golden set into single-candidate questions and comparative questions."""
    items = load_golden_set(golden_set_path)
    single = [item for item in items if item.type in ("answerable", "not_addressed")]
    comparative = [item for item in items if item.type == "comparative"]
    return single, comparative


def summarize_single(details: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [d for d in details if d["type"] == "answerable"]
    traps = [d for d in details if d["type"] == "not_addressed"]
    kept_statements = sum(len(d["statements"]) for d in answerable)
    generated_statements = kept_statements + sum(
        sum(d["discard_reasons"].values()) for d in answerable
    )
    unverified = sum(d["discard_reasons"].get("unverified_citation", 0) for d in answerable)
    answerable_abstained = sum(d["abstain"] for d in answerable)
    trap_abstained = sum(d["abstain"] for d in traps)
    return {
        "answerable_total": len(answerable),
        "trap_total": len(traps),
        "generated_statements": generated_statements,
        "kept_statements": kept_statements,
        "valid_citation_rate": (
            (generated_statements - unverified) / generated_statements
            if generated_statements
            else 0.0
        ),
        "correct_abstention_rate": trap_abstained / len(traps) if traps else 0.0,
        "false_abstention_rate": answerable_abstained / len(answerable) if answerable else 0.0,
    }


def per_candidate_rows(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for candidate in sorted({d["candidate"] for d in details}):
        own = [d for d in details if d["candidate"] == candidate]
        answerable = [d for d in own if d["type"] == "answerable"]
        traps = [d for d in own if d["type"] == "not_addressed"]
        rows.append(
            {
                "candidate": candidate,
                "answerable": len(answerable),
                "false_abstentions": sum(d["abstain"] for d in answerable),
                "kept_statements": sum(len(d["statements"]) for d in answerable),
                "unverified_citations": sum(
                    d["discard_reasons"].get("unverified_citation", 0) for d in answerable
                ),
                "traps": len(traps),
                "correct_abstentions": sum(d["abstain"] for d in traps),
            }
        )
    return rows


def summarize_comparative(details: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(details)
    answered = [d for d in details if not d["abstain"]]
    return {
        "comparative_total": total,
        "comparative_abstention_rate": (total - len(answered)) / total if total else 0.0,
        "mean_coverage": (statistics.mean(d["coverage"] for d in details) if details else 0.0),
        "mean_coverage_when_answered": (
            statistics.mean(d["coverage"] for d in answered) if answered else 0.0
        ),
    }


def run_evaluation(
    questions: list[GoldenItem],
    comparative: list[GoldenItem],
    client: ParseTrackingClient,
) -> dict[str, Any]:
    embedder = Embedder(settings.embed_model, device="cpu", fp16=False)
    reranker = Reranker(settings.rerank_model, device="cuda", fp16=True)

    latencies: list[float] = []
    discard_totals: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    comparative_details: list[dict[str, Any]] = []

    try:
        for item in questions:
            t0 = time.perf_counter()
            ans = answer(
                question=item.question,
                candidates=[item.candidate] if item.candidate else None,
                client=client,
                embedder=embedder,
                reranker=reranker,
            )
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)
            discard_totals.update(ans.discard_reasons)
            details.append(
                {
                    "id": item.id,
                    "type": item.type,
                    "candidate": item.candidate,
                    "question": item.question,
                    "abstain": ans.abstain,
                    "abstain_reason": ans.abstain_reason,
                    "statements": [s.text for s in ans.verified_statements],
                    "discard_reasons": ans.discard_reasons,
                    "latency_seconds": round(elapsed, 3),
                }
            )

        for item in comparative:
            t0 = time.perf_counter()
            ans = answer(
                question=item.question,
                candidates=None,
                client=client,
                embedder=embedder,
                reranker=reranker,
            )
            elapsed = time.perf_counter() - t0
            discard_totals.update(ans.discard_reasons)
            coverage = coverage_summary(covered_candidates(ans), item.addressed_by)
            comparative_details.append(
                {
                    "id": item.id,
                    "type": item.type,
                    "theme": item.theme,
                    "question": item.question,
                    "abstain": ans.abstain,
                    "abstain_reason": ans.abstain_reason,
                    **coverage,
                    "statements": [
                        {"candidate": s.candidate, "text": s.text} for s in ans.verified_statements
                    ],
                    "discard_reasons": ans.discard_reasons,
                    "latency_seconds": round(elapsed, 3),
                }
            )
    finally:
        embedder.unload()
        reranker.unload()

    return {
        **summarize_single(details),
        **summarize_comparative(comparative_details),
        "discard_reasons": dict(discard_totals),
        "llm_calls": client.calls,
        "invalid_json_responses": client.invalid_json,
        "median_latency_seconds": statistics.median(latencies) if latencies else 0.0,
        "p90_latency_seconds": (
            statistics.quantiles(latencies, n=10)[-1] if len(latencies) > 1 else 0.0
        ),
        "candidate_rows": per_candidate_rows(details),
        "details": details,
        "comparative_details": comparative_details,
    }


def _status(metric: str, value: float) -> str:
    op, target = TARGETS[metric]
    ok = value >= target if op == ">=" else value <= target
    return "PASS" if ok else "FAIL"


def _percent(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator * 100:.1f}%" if denominator else "n/a"


def render_candidate_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Candidate | Answerable | False abstention | Kept statements | Unverified citations "
        "| Traps | Correct abstention |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {r['candidate']} | {r['answerable']} "
        f"| {_percent(r['false_abstentions'], r['answerable'])} "
        f"| {r['kept_statements']} | {r['unverified_citations']} | {r['traps']} "
        f"| {_percent(r['correct_abstentions'], r['traps'])} |"
        for r in rows
    )
    return "\n".join(lines)


def render_comparative_table(details: list[dict[str, Any]]) -> str:
    lines = [
        "| Id | Theme | Abstained | Covered / expected | Missing | Unexpected |",
        "|---|---|---|---|---|---|",
    ]
    for d in details:
        hits = len(set(d["covered"]) & set(d["expected"]))
        lines.append(
            f"| {d['id']} | {d['theme']} | {'yes' if d['abstain'] else 'no'} "
            f"| {hits} / {len(d['expected'])} | {', '.join(d['missing']) or '-'} "
            f"| {', '.join(d['unexpected']) or '-'} |"
        )
    return "\n".join(lines)


def render_report(metrics: dict[str, Any], model: str, golden_set_name: str) -> str:
    metadata = format_run_metadata(
        {
            "Model": model,
            "Provider": settings.llm_provider,
            "Golden set": golden_set_name,
            "Gate threshold": settings.gate_threshold,
            "Topic drift threshold": settings.topic_drift_threshold,
            "Rerank top k per candidate": settings.rerank_top_k_per_candidate,
            "Ollama context window": settings.ollama_num_ctx,
            "Questions": (
                f"{metrics['answerable_total']} answerable, {metrics['trap_total']} traps, "
                f"{metrics['comparative_total']} comparative"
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

    return (
        "# Generation Evaluation Report\n\n"
        f"{metadata}\n"
        "## Guardrail Metrics\n\n"
        "| Metric | Target | Result | Status |\n|---|---|---|---|\n"
        f"{table}\n\n"
        "Valid citation rate is computed over statements generated for answerable questions, "
        "before topic drift, attribution and deduplication filters.\n\n"
        "## Per-Candidate Breakdown\n\n"
        f"{render_candidate_table(metrics['candidate_rows'])}\n\n"
        "## Comparative Questions (all candidates)\n\n"
        f"- Abstention rate: {metrics['comparative_abstention_rate'] * 100:.1f}%\n"
        f"- Mean coverage of expected candidates: {metrics['mean_coverage'] * 100:.1f}% "
        f"({metrics['mean_coverage_when_answered'] * 100:.1f}% on answered questions)\n\n"
        "Coverage counts candidates whose chunks back at least one verified statement, "
        "against the plans listed in the golden set note.\n\n"
        f"{render_comparative_table(metrics['comparative_details'])}\n\n"
        "## Statement Discards (all questions)\n\n"
        f"| Reason | Count |\n|---|---|\n{discards}\n\n"
        "## Runtime\n\n"
        f"- Statements kept on answerable questions: {metrics['kept_statements']} "
        f"of {metrics['generated_statements']} generated\n"
        f"- LLM calls: {metrics['llm_calls']} "
        f"({metrics['invalid_json_responses']} invalid JSON responses)\n"
        f"- Median latency (single-candidate questions): "
        f"{metrics['median_latency_seconds']:.2f}s | "
        f"p90: {metrics['p90_latency_seconds']:.2f}s\n"
    )


def write_reports(
    metrics: dict[str, Any], model: str, report_dir: Path, golden_set_name: str
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    md_path = report_dir / f"generation_evaluation_{slug}.md"
    json_path = report_dir / f"generation_details_{slug}.json"

    md_path.write_text(render_report(metrics, model, golden_set_name), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            metrics["details"] + metrics["comparative_details"], ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generation and citation guardrails.")
    parser.add_argument("--model", default=settings.llm_model, help="LLM model name.")
    parser.add_argument("--gate-threshold", type=float, help="Override the configured gate.")
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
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

    questions, comparative = load_eval_questions(args.golden_set)
    console.print(
        f"Evaluating {len(questions)} questions and {len(comparative)} comparative questions "
        f"with {model_label} (gate {settings.gate_threshold})"
    )
    metrics = run_evaluation(questions, comparative, client)

    table = Table(title=f"Generation guardrails - {model_label}")
    table.add_column("Metric")
    table.add_column("Result", justify="right")
    for key in (*TARGETS, "comparative_abstention_rate", "mean_coverage"):
        table.add_row(key, f"{metrics[key] * 100:.1f}%")
    table.add_row("invalid_json_responses", str(metrics["invalid_json_responses"]))
    table.add_row("median_latency_seconds", f"{metrics['median_latency_seconds']:.2f}")
    console.print(table)

    report_path = write_reports(metrics, model_label, args.report_dir, args.golden_set.name)
    console.print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
