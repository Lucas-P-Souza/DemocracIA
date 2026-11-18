from __future__ import annotations

import unicodedata
from pathlib import Path

import yaml

from democracia.schemas import Candidate
from democracia.settings import PROJECT_ROOT

CANDIDATES_FILE = PROJECT_ROOT / "config" / "candidates.yaml"


def display_sort_key(text: str) -> str:
    """Accent- and case-insensitive sort key for PT-BR display names."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def load_candidates(
    config_file: Path = CANDIDATES_FILE, *, sort_by_ballot_name: bool = True
) -> list[Candidate]:
    """Configured candidates, alphabetical by ballot name unless config order is requested."""
    if not config_file.exists():
        return []
    with open(config_file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    candidates = [Candidate(**c) for c in data.get("candidates", [])]
    if not sort_by_ballot_name:
        return candidates
    return sorted(candidates, key=lambda c: display_sort_key(c.ballot_name or c.name))
