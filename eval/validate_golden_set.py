import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from democracia.evaluation.golden_set import (
    extract_page_texts,
    load_golden_set,
    validate_golden_set,
)
from democracia.settings import PROJECT_ROOT, settings
from democracia.textutils import normalize

DEFAULT_GOLDEN_SET = PROJECT_ROOT / "eval" / "golden_set_v2.jsonl"


def load_yaml_list(path: Path, key: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get(key, [])


def load_chunk_texts(chunks_file: Path) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = defaultdict(list)
    with open(chunks_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunk = json.loads(line)
                texts[chunk["candidate"]].append(normalize(chunk["text"]))
    return texts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check the golden set against the source PDFs and the chunk index."
    )
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.data_dir,
        help="Directory holding raw/<pdf> and index/chunks.jsonl.",
    )
    args = parser.parse_args()

    candidates = load_yaml_list(PROJECT_ROOT / "config" / "candidates.yaml", "candidates")
    themes = {t["id"] for t in load_yaml_list(PROJECT_ROOT / "config" / "themes.yaml", "themes")}
    pdf_pages = {
        c["slug"]: extract_page_texts(args.data_dir / "raw" / c["pdf_filename"]) for c in candidates
    }
    chunk_texts = load_chunk_texts(args.data_dir / "index" / "chunks.jsonl")
    items = load_golden_set(args.golden_set)

    errors = validate_golden_set(items, pdf_pages, chunk_texts, themes)
    for error in errors:
        print(f"FAIL {error}")

    by_type = Counter(item.type for item in items)
    print(
        f"{len(items)} items ({', '.join(f'{k}: {v}' for k, v in sorted(by_type.items()))}), "
        f"{len(errors)} failures"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
