from __future__ import annotations

from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from democracia.schemas import Chunk
from democracia.settings import PROJECT_ROOT, settings


def load_theme_taxonomy() -> dict[str, dict[str, Any]]:
    path = PROJECT_ROOT / "config" / "themes.yaml"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {item["id"]: item for item in data.get("themes", [])}


def load_indexed_chunks(candidate_slug: str | None = None) -> list[Chunk]:
    chunks_path = settings.index_dir / "chunks.jsonl"
    if not chunks_path.exists():
        return []

    chunks: list[Chunk] = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk = Chunk.model_validate_json(line)
            if candidate_slug is None or chunk.candidate == candidate_slug:
                chunks.append(chunk)
    return chunks


class EmbeddingClassificationDataset(Dataset):
    def __init__(
        self,
        embeddings: np.ndarray,
        theme_labels: np.ndarray | None = None,
        proposal_labels: np.ndarray | None = None,
    ) -> None:
        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.theme_labels = (
            torch.tensor(theme_labels, dtype=torch.long) if theme_labels is not None else None
        )
        self.proposal_labels = (
            torch.tensor(proposal_labels, dtype=torch.float32)
            if proposal_labels is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {"embedding": self.embeddings[idx]}
        if self.theme_labels is not None:
            item["theme_label"] = self.theme_labels[idx]
        if self.proposal_labels is not None:
            item["proposal_label"] = self.proposal_labels[idx]
        return item
