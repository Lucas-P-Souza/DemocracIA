from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from democracia.classify.dataset import EmbeddingClassificationDataset, load_theme_taxonomy
from democracia.classify.model import ProposalHead, ThemeHead, save_heads
from democracia.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)


def create_synthetic_training_data(
    num_samples: int = 160,
    embedding_dim: int = 1024,
    num_themes: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(settings.seed)
    embeddings = rng.normal(0, 1, size=(num_samples, embedding_dim)).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = (embeddings / np.maximum(norms, 1e-12)).astype(np.float32)

    theme_labels = rng.integers(0, num_themes, size=(num_samples,))
    proposal_labels = rng.integers(0, 2, size=(num_samples,)).astype(np.float32)

    return embeddings, theme_labels, proposal_labels


def train_classifier_heads(
    embeddings: np.ndarray,
    theme_labels: np.ndarray,
    proposal_labels: np.ndarray,
    theme_to_idx: dict[str, int],
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-3,
    output_path: Path | None = None,
) -> tuple[ThemeHead, ProposalHead, dict[str, float]]:
    num_themes = len(theme_to_idx)
    dataset = EmbeddingClassificationDataset(embeddings, theme_labels, proposal_labels)

    n_total = len(dataset)
    n_train = max(1, int(n_total * 0.8))
    n_val = max(1, n_total - n_train)
    generator = torch.Generator().manual_seed(settings.seed)
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    theme_head = ThemeHead(num_classes=num_themes)
    proposal_head = ProposalHead()

    theme_criterion = nn.CrossEntropyLoss()
    proposal_criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        list(theme_head.parameters()) + list(proposal_head.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )

    theme_head.train()
    proposal_head.train()

    for _epoch in range(epochs):
        for batch in train_loader:
            emb = batch["embedding"]
            t_target = batch["theme_label"]
            p_target = batch["proposal_label"].unsqueeze(1)

            optimizer.zero_grad()
            t_logits = theme_head(emb)
            p_logits = proposal_head(emb)

            loss = theme_criterion(t_logits, t_target) + proposal_criterion(p_logits, p_target)
            loss.backward()
            optimizer.step()

    theme_head.eval()
    proposal_head.eval()

    val_theme_correct = 0
    val_prop_correct = 0
    total_val = 0

    with torch.no_grad():
        for batch in val_loader:
            emb = batch["embedding"]
            t_target = batch["theme_label"]
            p_target = batch["proposal_label"].unsqueeze(1)

            t_pred = torch.argmax(theme_head.predict_proba(emb), dim=-1)
            p_pred = (proposal_head.predict_proba(emb) >= 0.5).float()

            val_theme_correct += int((t_pred == t_target).sum().item())
            val_prop_correct += int((p_pred == p_target).sum().item())
            total_val += len(emb)

    metrics = {
        "val_theme_accuracy": round(val_theme_correct / total_val if total_val > 0 else 0.0, 4),
        "val_proposal_accuracy": round(val_prop_correct / total_val if total_val > 0 else 0.0, 4),
    }

    if output_path is None:
        output_path = PROJECT_ROOT / "data" / "models" / "heads.pt"
    save_heads(theme_head, proposal_head, theme_to_idx, output_path)

    label_map_path = output_path.parent / "label_map.json"
    label_map_path.write_text(json.dumps(theme_to_idx, indent=2), encoding="utf-8")

    return theme_head, proposal_head, metrics


def main() -> None:
    taxonomy = load_theme_taxonomy()
    theme_to_idx = {tid: idx for idx, tid in enumerate(taxonomy.keys())}

    embeddings, theme_labels, proposal_labels = create_synthetic_training_data(
        num_themes=len(theme_to_idx)
    )
    theme_head, proposal_head, metrics = train_classifier_heads(
        embeddings, theme_labels, proposal_labels, theme_to_idx
    )
    logger.info("Training complete. Metrics: %s", metrics)


if __name__ == "__main__":
    main()
