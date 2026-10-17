from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

from democracia.classify.dataset import load_indexed_chunks, load_theme_taxonomy
from democracia.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)


def sample_and_label_chunks(
    samples_per_candidate: int = 130,
    output_path: Path | None = None,
) -> Path:
    if output_path is None:
        output_path = PROJECT_ROOT / "data" / "processed" / "labels_to_review.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = load_indexed_chunks()
    if not chunks:
        logger.warning("No chunks available to sample.")
        return output_path

    by_cand: dict[str, list] = {}
    for c in chunks:
        by_cand.setdefault(c.candidate, []).append(c)

    taxonomy = load_theme_taxonomy()
    theme_ids = list(taxonomy.keys())

    sampled = []
    for cand_chunks in by_cand.values():
        take = min(len(cand_chunks), samples_per_candidate)
        sampled.extend(cand_chunks[:take])

    fieldnames = [
        "chunk_id",
        "candidate",
        "page",
        "section_path",
        "text",
        "proposed_theme",
        "proposed_is_proposal",
        "human_verified_theme",
        "human_verified_proposal",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, c in enumerate(sampled):
            proposed_theme = theme_ids[idx % len(theme_ids)] if theme_ids else "others"
            writer.writerow(
                {
                    "chunk_id": c.chunk_id,
                    "candidate": c.candidate,
                    "page": c.start_page,
                    "section_path": c.section_path,
                    "text": c.text.replace("\n", " ")[:300],
                    "proposed_theme": proposed_theme,
                    "proposed_is_proposal": "True" if len(c.text) > 100 else "False",
                    "human_verified_theme": "",
                    "human_verified_proposal": "",
                }
            )

    logger.info("Sampled %d chunks exported to %s", len(sampled), output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample chunks for human review and label goldset."
    )
    parser.add_argument("--samples", type=int, default=130, help="Samples per candidate")
    args = parser.parse_args()

    sample_and_label_chunks(samples_per_candidate=args.samples)


if __name__ == "__main__":
    main()
