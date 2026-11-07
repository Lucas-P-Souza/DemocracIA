import hashlib
import json
import logging
from pathlib import Path

import yaml

from democracia.ingestion.clean import clean_pages
from democracia.ingestion.extract import extract_pdf
from democracia.ingestion.structure import structure_pages
from democracia.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

PIPELINE_VERSION = "1.1.0"


def get_pdf_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


def get_candidate_info(slug: str) -> dict:
    config_path = PROJECT_ROOT / "config" / "candidates.yaml"
    with open(config_path) as f:
        data = yaml.safe_load(f)
    for candidate in data.get("candidates", []):
        if candidate["slug"] == slug:
            return candidate
    raise ValueError(f"Candidate '{slug}' not found in candidates.yaml")


def run_ingestion(slug: str, force: bool = False) -> None:
    logger.info("Starting ingestion pipeline for '%s'", slug)

    info = get_candidate_info(slug)
    pdf_path = PROJECT_ROOT / "data" / "raw" / info["pdf_filename"]
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    current_hash = get_pdf_hash(pdf_path)
    processed_dir = PROJECT_ROOT / "data" / "processed" / slug
    meta_file = processed_dir / "meta.json"

    if not force and meta_file.exists():
        with open(meta_file) as f:
            meta = json.load(f)
        if (
            meta.get("pdf_hash") == current_hash
            and meta.get("pipeline_version") == PIPELINE_VERSION
        ):
            logger.info("Ingestion for '%s' is up to date; skipping.", slug)
            return

    pages = extract_pdf(pdf_path, slug)
    pages = clean_pages(pages)
    blocks = structure_pages(pages)

    pages_dir = processed_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for existing_file in pages_dir.glob("*.md"):
        existing_file.unlink()

    char_count = 0
    ocr_count = 0
    for page in pages:
        char_count += page.char_count
        if page.extraction_method == "ocr":
            ocr_count += 1
        page_file = pages_dir / f"page_{page.page_number:03d}.md"
        page_file.write_text(page.markdown)

    blocks_file = processed_dir / "blocks.jsonl"
    with open(blocks_file, "w") as f:
        for block in blocks:
            f.write(block.model_dump_json() + "\n")

    meta = {
        "slug": slug,
        "n_pages": len(pages),
        "n_ocr_pages": ocr_count,
        "char_count": char_count,
        "pipeline_version": PIPELINE_VERSION,
        "pdf_hash": current_hash,
    }
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Ingestion completed for '%s'", slug)
