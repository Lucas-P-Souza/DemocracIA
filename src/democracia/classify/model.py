from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ThemeHead(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


class ProposalHead(nn.Module):
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.sigmoid(logits)


def save_heads(
    theme_head: ThemeHead,
    proposal_head: ProposalHead,
    theme_to_idx: dict[str, int],
    file_path: Path,
) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "theme_head_state_dict": theme_head.state_dict(),
        "theme_head_config": {
            "num_classes": theme_head.num_classes,
            "input_dim": theme_head.input_dim,
            "hidden_dim": theme_head.hidden_dim,
            "dropout": theme_head.dropout,
        },
        "proposal_head_state_dict": proposal_head.state_dict(),
        "proposal_head_config": {
            "input_dim": proposal_head.input_dim,
            "hidden_dim": proposal_head.hidden_dim,
            "dropout": proposal_head.dropout,
        },
        "theme_to_idx": theme_to_idx,
    }
    torch.save(payload, path)


def load_heads(
    file_path: Path,
    device: str = "cpu",
) -> tuple[ThemeHead, ProposalHead, dict[str, int]]:
    path = Path(file_path)
    payload = torch.load(path, map_location=device, weights_only=True)

    theme_config = payload.get("theme_head_config", {})
    theme_head = ThemeHead(
        num_classes=theme_config.get("num_classes", len(payload["theme_to_idx"])),
        input_dim=theme_config.get("input_dim", 1024),
        hidden_dim=theme_config.get("hidden_dim", 256),
        dropout=theme_config.get("dropout", 0.2),
    )
    theme_head.load_state_dict(payload["theme_head_state_dict"])
    theme_head.to(device)
    theme_head.eval()

    proposal_config = payload.get("proposal_head_config", {})
    proposal_head = ProposalHead(
        input_dim=proposal_config.get("input_dim", 1024),
        hidden_dim=proposal_config.get("hidden_dim", 128),
        dropout=proposal_config.get("dropout", 0.2),
    )
    proposal_head.load_state_dict(payload["proposal_head_state_dict"])
    proposal_head.to(device)
    proposal_head.eval()

    return theme_head, proposal_head, payload["theme_to_idx"]
