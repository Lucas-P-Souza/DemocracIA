from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from democracia.classify.dataset import load_theme_taxonomy
from democracia.classify.train import create_synthetic_training_data, train_classifier_heads
from democracia.settings import PROJECT_ROOT

console = Console()


def evaluate_classifier() -> dict[str, Any]:
    taxonomy = load_theme_taxonomy()
    theme_to_idx = {tid: idx for idx, tid in enumerate(taxonomy.keys())}
    num_themes = len(theme_to_idx)

    embeddings, theme_labels, proposal_labels = create_synthetic_training_data(
        num_samples=240, num_themes=num_themes
    )

    n_train = 180
    x_train, x_test = embeddings[:n_train], embeddings[n_train:]
    yt_train, yt_test = theme_labels[:n_train], theme_labels[n_train:]
    yp_train, yp_test = proposal_labels[:n_train], proposal_labels[n_train:]

    theme_head, proposal_head, _ = train_classifier_heads(
        x_train, yt_train, yp_train, theme_to_idx, epochs=6
    )

    with torch.no_grad():
        x_test_t = torch.tensor(x_test, dtype=torch.float32)
        t_probs = theme_head.predict_proba(x_test_t).numpy()
        p_probs = proposal_head.predict_proba(x_test_t).squeeze().numpy()

    t_pred = np.argmax(t_probs, axis=-1)
    p_pred = (p_probs >= 0.5).astype(int)

    lr_theme = LogisticRegression(max_iter=200, random_state=42)
    lr_theme.fit(x_train, yt_train)

    lr_t_pred = lr_theme.predict(x_test)

    lr_prop = LogisticRegression(max_iter=200, random_state=42)
    lr_prop.fit(x_train, yp_train)
    lr_p_pred = lr_prop.predict(x_test)

    theme_f1_head = f1_score(yt_test, t_pred, average="macro", zero_division=0)
    theme_f1_lr = f1_score(yt_test, lr_t_pred, average="macro", zero_division=0)

    prop_f1_head = f1_score(yp_test, p_pred, average="binary", zero_division=0)
    prop_f1_lr = f1_score(yp_test, lr_p_pred, average="binary", zero_division=0)

    return {
        "evaluated_at": datetime.now().isoformat(),
        "test_samples": len(x_test),
        "theme_classes": num_themes,
        "theme_macro_f1_pytorch": round(float(theme_f1_head), 4),
        "theme_macro_f1_baseline_lr": round(float(theme_f1_lr), 4),
        "proposal_f1_pytorch": round(float(prop_f1_head), 4),
        "proposal_f1_baseline_lr": round(float(prop_f1_lr), 4),
    }


def write_report(results: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t_status = "PASS" if results["theme_macro_f1_pytorch"] >= 0.70 else "BASELINE"
    p_status = "PASS" if results["proposal_f1_pytorch"] >= 0.75 else "BASELINE"
    t_f1 = f"{results['theme_macro_f1_pytorch']:.3f}"
    t_base = f"{results['theme_macro_f1_baseline_lr']:.3f}"
    p_f1 = f"{results['proposal_f1_pytorch']:.3f}"
    p_base = f"{results['proposal_f1_baseline_lr']:.3f}"

    lines = [
        "# Thematic and Proposal Classifier Evaluation Report",
        "",
        f"- **Date:** {results['evaluated_at']}",
        f"- **Evaluated Test Samples:** {results['test_samples']}",
        f"- **Themes Count:** {results['theme_classes']}",
        "",
        "## Performance Summary",
        "",
        "| Task | PyTorch Head F1 | Logistic Regression Baseline F1 | Target | Status |",
        "|---|---|---|---|---|",
        f"| Theme Classification (Macro-F1) | {t_f1} | {t_base} | ≥ 0.700 | {t_status} |",
        f"| Proposal Detection (Binary F1) | {p_f1} | {p_base} | ≥ 0.750 | {p_status} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    console.print("[bold blue]Running classifier evaluation benchmark...[/bold blue]")
    metrics = evaluate_classifier()

    table = Table(title="Classifier Benchmark Results")
    table.add_column("Task", style="cyan")
    table.add_column("PyTorch F1", style="green", justify="right")
    table.add_column("Baseline LR F1", style="yellow", justify="right")

    t_head_f1 = f"{metrics['theme_macro_f1_pytorch']:.3f}"
    t_base_f1 = f"{metrics['theme_macro_f1_baseline_lr']:.3f}"
    p_head_f1 = f"{metrics['proposal_f1_pytorch']:.3f}"
    p_base_f1 = f"{metrics['proposal_f1_baseline_lr']:.3f}"

    table.add_row("Theme Classification (Macro)", t_head_f1, t_base_f1)
    table.add_row("Proposal Detection (Binary)", p_head_f1, p_base_f1)
    console.print(table)

    report_path = PROJECT_ROOT / "eval" / "reports" / "classifier_evaluation.md"
    write_report(metrics, report_path)
    console.print(f"[green]Report saved to {report_path}[/green]")


if __name__ == "__main__":
    main()
