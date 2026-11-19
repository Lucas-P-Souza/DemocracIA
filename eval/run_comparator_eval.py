from __future__ import annotations

import argparse
import json
import logging
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from run_metadata import format_run_metadata

from democracia.comparator.build import (
    StaleComparisonError,
    build_comparisons,
    index_fingerprint_if_present,
    load_candidates,
    read_served_comparison,
)
from democracia.generation.verify import (
    filter_unsupported_numbers,
    filter_unsupported_statements,
    normalize_statement_form,
    verify_answer,
)
from democracia.retrieval.gate import calibrate_gate
from democracia.schemas import Chunk, GeneratedAnswer, RetrievedChunk, Statement
from democracia.settings import PROJECT_ROOT, settings
from democracia.textutils import normalize

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_REGRESSION_SET = PROJECT_ROOT / "eval" / "comparator_regression.jsonl"
TARGETS = {"must_cover_recall": 0.85, "must_abstain_precision": 0.80}
ADVISORY_CHECKS = frozenset({"possible_past_action"})
# Preterite and past-participle markers that usually introduce a record of past actions
# ("Adotamos", "foram entregues") rather than a commitment; flagged for manual review only.
PAST_ACTION_RE = re.compile(
    r"\b(foi|foram|fizemos|tivemos|criamos|recriamos|retomamos|implantamos|implementamos|"
    r"aprovamos|lancamos|reduzimos|ampliamos|expandimos|investimos|entregamos|adotamos|"
    r"garantimos|voltamos|construimos|conquistamos|aumentamos)\b"
)


def load_regression_set(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_chunks() -> dict[str, Chunk]:
    chunks_file = settings.index_dir / "chunks.jsonl"
    with chunks_file.open(encoding="utf-8") as f:
        return {
            row["chunk_id"]: Chunk.model_validate(row) for row in (json.loads(line) for line in f)
        }


def load_cells(
    comparisons_dir: Path, themes: set[str], built: dict[str, Path] | None = None
) -> dict[tuple[str, str], dict[str, Any]]:
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for theme in themes:
        path = (built or {}).get(theme, comparisons_dir / f"{theme}.json")
        if not path.exists():
            logger.warning("Missing comparison file: %s", path)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for slug, cell in data.get("candidates", {}).items():
            cells[(theme, slug)] = cell
    return cells


def check_statement(
    statement: dict[str, Any], candidate: dict[str, Any], chunks: dict[str, Chunk]
) -> list[str]:
    """Names of the automated faithfulness checks a stored statement fails."""
    failures: list[str] = []
    ballot_name = candidate.get("ballot_name") or candidate["name"]
    variants = [candidate.get("name", ""), *candidate.get("aliases", [])]
    if normalize_statement_form(statement["text"], ballot_name, variants) != statement["text"]:
        failures.append("statement_form")

    parsed = Statement.model_validate(statement)
    cited = [
        RetrievedChunk(chunk=chunks[c.chunk_id]) for c in parsed.citations if c.chunk_id in chunks
    ]
    verified, unverified = verify_answer(GeneratedAnswer(no_base=False, statements=[parsed]), cited)
    if unverified or any(len(v.citations) != len(parsed.citations) for v in verified):
        failures.append("citation_not_literal")
    if verified and filter_unsupported_numbers(verified)[1]:
        failures.append("unsupported_number")
    if verified and filter_unsupported_statements(verified)[1]:
        failures.append("unsupported_statement")
    if any(PAST_ACTION_RE.search(normalize(c.literal_excerpt)) for c in parsed.citations):
        failures.append("possible_past_action")
    return failures


def _evidence_rank(cell: dict[str, Any], evidence_ids: list[str]) -> int | None:
    retrieved = cell.get("diagnostics", {}).get("retrieved", [])
    ranks = [i + 1 for i, item in enumerate(retrieved) if item["chunk_id"] in evidence_ids]
    return min(ranks) if ranks else None


def score(
    rows: list[dict[str, Any]],
    cells: dict[tuple[str, str], dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    chunks: dict[str, Chunk],
) -> dict[str, Any]:
    per_candidate: dict[str, Counter[str]] = defaultdict(Counter)
    details: list[dict[str, Any]] = []
    check_failures: Counter[str] = Counter()
    flagged: list[dict[str, Any]] = []
    statements_checked = 0
    for row in rows:
        key = (row["theme"], row["candidate"])
        cell = cells.get(key)
        if cell is None:
            raise ValueError(f"No built cell for {key}")
        expected_cover = row["expected"] == "covered"
        correct = cell["covered"] == expected_cover
        bucket = "cover" if expected_cover else "abstain"
        per_candidate[row["candidate"]][f"{bucket}_total"] += 1
        per_candidate[row["candidate"]][f"{bucket}_ok"] += correct
        cited_ids = {s["chunk_id"] for s in cell.get("sources", [])}
        details.append(
            {
                "theme": row["theme"],
                "candidate": row["candidate"],
                "expected": row["expected"],
                "status": cell["status"],
                "correct": correct,
                "attempts": cell.get("attempts"),
                "best_rerank_score": cell.get("best_rerank_score"),
                "cites_evidence": bool(cited_ids & set(row["evidence_chunk_ids"])),
                "evidence_rank": _evidence_rank(cell, row["evidence_chunk_ids"]),
                "discard_reasons": cell.get("discard_reasons", {}),
                "statements": [s["text"] for s in cell.get("statements", [])],
            }
        )
        for statement in cell.get("statements", []):
            statements_checked += 1
            failures = check_statement(statement, candidates[row["candidate"]], chunks)
            check_failures.update(failures)
            if failures:
                flagged.append({**details[-1], "statement": statement, "failures": failures})

    cover = [d for d in details if d["expected"] == "covered"]
    covered_as_expected = [d for d in cover if d["correct"]]
    abstain = [d for d in details if d["expected"] == "absent"]
    scored = [
        (d["best_rerank_score"], d["expected"])
        for d in details
        if d["best_rerank_score"] is not None
    ]
    cover_scores = [s for s, e in scored if e == "covered"]
    abstain_scores = [s for s, e in scored if e == "absent"]
    gate = calibrate_gate(cover_scores, abstain_scores) if cover_scores and abstain_scores else None
    return {
        "must_cover_recall": sum(d["correct"] for d in cover) / len(cover) if cover else 1.0,
        "must_abstain_precision": (
            sum(d["correct"] for d in abstain) / len(abstain) if abstain else 1.0
        ),
        "must_cover_cites_evidence": (
            sum(d["cites_evidence"] for d in covered_as_expected) / len(covered_as_expected)
            if covered_as_expected
            else 1.0
        ),
        "must_cover": len(cover),
        "must_abstain": len(abstain),
        "statements_checked": statements_checked,
        "check_failures": dict(check_failures),
        "gate_calibration": None
        if gate is None
        else {
            "threshold": round(gate.threshold, 4),
            "cover_pass_rate": gate.answerable_pass_rate,
            "abstain_block_rate": gate.trap_block_rate,
        },
        "per_candidate": {slug: dict(c) for slug, c in sorted(per_candidate.items())},
        "details": details,
        "flagged_statements": flagged,
    }


def check_all_statements(
    comparisons_dir: Path, candidates: dict[str, dict[str, Any]], chunks: dict[str, Chunk]
) -> dict[str, Any]:
    """Faithfulness checks over the statements of every comparison file the API would serve.

    Partial files and files built on another index are ignored; statements citing chunks the
    index no longer holds are counted in `skipped` instead of checked.
    """
    fingerprint = index_fingerprint_if_present()
    failures: Counter[str] = Counter()
    flagged: list[dict[str, Any]] = []
    checked = 0
    skipped = 0
    for path in sorted(comparisons_dir.glob("*.json")):
        try:
            data = read_served_comparison(path, fingerprint)
        except StaleComparisonError:
            logger.warning("Skipping %s: built on another index.", path.name)
            continue
        if data is None:
            continue
        for slug, cell in data.get("candidates", {}).items():
            for statement in cell.get("statements", []):
                cited = [c["chunk_id"] for c in statement.get("citations", [])]
                if slug not in candidates or any(chunk_id not in chunks for chunk_id in cited):
                    skipped += 1
                    continue
                checked += 1
                found = check_statement(statement, candidates[slug], chunks)
                failures.update(found)
                if found:
                    flagged.append(
                        {"theme": path.stem, "candidate": slug, "statement": statement["text"]}
                        | {"failures": found}
                    )
    return {
        "statements_checked": checked,
        "statements_skipped": skipped,
        "check_failures": dict(failures),
        "flagged": flagged,
    }


def render_report(metrics: dict[str, Any], run: dict[str, object]) -> str:
    lines = ["# Comparator Regression Evaluation", "", format_run_metadata(run)]
    lines += ["| Metric | Value | Target |", "|---|---|---|"]
    for name, target in TARGETS.items():
        lines.append(f"| {name} | {metrics[name]:.3f} | >= {target:.2f} |")
    lines.append(
        f"| must_cover_cites_evidence | {metrics['must_cover_cites_evidence']:.3f} | "
        "advisory: covered cells citing the labelled evidence chunk |"
    )
    lines.append(f"| statements_checked | {metrics['statements_checked']} | |")
    for name, count in sorted(metrics["check_failures"].items()):
        target = "review" if name in ADVISORY_CHECKS else "0"
        lines.append(f"| check `{name}` failures | {count} | {target} |")
    gate = metrics["gate_calibration"]
    if gate:
        lines += [
            "",
            f"Best-separating comparator gate on this set: {gate['threshold']} "
            f"(must-cover pass {gate['cover_pass_rate']:.2f}, "
            f"must-abstain block {gate['abstain_block_rate']:.2f}).",
        ]
    lines += ["", "| Candidate | Must-cover | Must-abstain |", "|---|---|---|"]
    for slug, c in metrics["per_candidate"].items():
        cover = f"{c.get('cover_ok', 0)}/{c['cover_total']}" if c.get("cover_total") else "-"
        abstain = (
            f"{c.get('abstain_ok', 0)}/{c['abstain_total']}" if c.get("abstain_total") else "-"
        )
        lines.append(f"| {slug} | {cover} | {abstain} |")
    misses = [d for d in metrics["details"] if not d["correct"]]
    if misses:
        lines += [
            "",
            "## Misses",
            "",
            "| Theme | Candidate | Expected | Status | Attempts | Evidence rank | Discards |",
            "|---|---|---|---|---|---|---|",
        ]
        for d in misses:
            lines.append(
                f"| {d['theme']} | {d['candidate']} | {d['expected']} | {d['status']} | "
                f"{d['attempts']} | {d['evidence_rank']} | {d['discard_reasons'] or ''} |"
            )
    if metrics["flagged_statements"]:
        lines += ["", "## Flagged statements", ""]
        for item in metrics["flagged_statements"]:
            excerpts = " / ".join(c["literal_excerpt"] for c in item["statement"]["citations"])
            lines.append(
                f"- {item['theme']} / {item['candidate']} {item['failures']}: "
                f'{item["statement"]["text"]} <- "{excerpts}"'
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate comparator cells on a regression set.")
    parser.add_argument("--regression-set", type=Path, default=DEFAULT_REGRESSION_SET)
    parser.add_argument(
        "--comparisons-dir",
        type=Path,
        help="Score existing comparison files instead of building the cells.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Where to build the cells (default: a temporary directory).",
    )
    parser.add_argument("--theme", action="append", help="Restrict to these themes.")
    parser.add_argument(
        "--check-all",
        action="store_true",
        help="Also run the faithfulness checks on every statement in the comparison files.",
    )
    parser.add_argument("--report", type=Path, help="Write the Markdown report here.")
    parser.add_argument("--details", type=Path, help="Write per-cell JSON details here.")
    args = parser.parse_args()

    rows = load_regression_set(args.regression_set)
    if args.theme:
        rows = [r for r in rows if r["theme"] in set(args.theme)]
    themes = {r["theme"] for r in rows}
    run: dict[str, object] = {"Regression set": args.regression_set.name, "Cells": len(rows)}

    with tempfile.TemporaryDirectory(prefix="comparator_eval_") as tmp:
        built: dict[str, Path] | None = None
        if args.comparisons_dir:
            comparisons_dir = args.comparisons_dir
            run["Source"] = str(comparisons_dir)
        else:
            comparisons_dir = args.output_dir or Path(tmp)
            requested: dict[str, list[str]] = defaultdict(list)
            for row in rows:
                requested[row["theme"]].append(row["candidate"])
            started = time.monotonic()
            built = build_comparisons(output_dir=comparisons_dir, cells=requested, force=True)
            elapsed = time.monotonic() - started
            run.update(
                {
                    "Model": settings.comparator_model,
                    "Build seconds": round(elapsed, 1),
                    "Seconds per cell": round(elapsed / len(rows), 1),
                    "Output": str(comparisons_dir),
                }
            )
        cells = load_cells(comparisons_dir, themes, built)
        candidates = {c["slug"]: c for c in load_candidates()}
        chunks = load_chunks()
        metrics = score(rows, cells, candidates, chunks)
        all_checks = (
            check_all_statements(comparisons_dir, candidates, chunks) if args.check_all else None
        )

    report = render_report(metrics, run)
    if all_checks is not None:
        metrics["all_statements"] = all_checks
        report += (
            f"\n## All statements\n\nChecked {all_checks['statements_checked']}, "
            f"skipped {all_checks['statements_skipped']}; failures: "
            f"{all_checks['check_failures'] or 'none'}.\n"
        )
        for item in all_checks["flagged"]:
            report += f"- {item['theme']} / {item['candidate']} {item['failures']}: "
            report += f"{item['statement']}\n"
    print(report)
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    if args.details:
        args.details.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
