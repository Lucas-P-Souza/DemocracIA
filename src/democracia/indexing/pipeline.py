import json
import logging

import yaml

from democracia.indexing.bm25 import build_bm25_index
from democracia.indexing.chunking import chunk_blocks
from democracia.indexing.embed import Embedder
from democracia.indexing.store import delete_candidate, delete_chunks, upsert_chunks
from democracia.schemas import Block, Candidate
from democracia.settings import settings

logger = logging.getLogger(__name__)


def get_candidate_info(slug: str) -> Candidate:
    config_path = settings.data_dir.parent / "config" / "candidates.yaml"
    with open(config_path) as f:
        data = yaml.safe_load(f)
    for c in data.get("candidates", []):
        if c["slug"] == slug:
            return Candidate(**c)
    raise ValueError(f"Candidate '{slug}' not found in candidates.yaml")


def load_blocks(slug: str) -> list[Block]:
    blocks_file = settings.processed_dir / slug / "blocks.jsonl"
    if not blocks_file.exists():
        raise FileNotFoundError(f"Blocks file not found: {blocks_file}")

    blocks = []
    with open(blocks_file) as f:
        for line in f:
            blocks.append(Block(**json.loads(line)))
    return blocks


def load_all_chunks_from_disk() -> dict[str, dict]:
    chunks_file = settings.index_dir / "chunks.jsonl"
    if not chunks_file.exists():
        return {}

    chunks_dict = {}
    with open(chunks_file) as f:
        for line in f:
            chunk_data = json.loads(line)
            chunks_dict[chunk_data["chunk_id"]] = chunk_data
    return chunks_dict


def save_all_chunks_to_disk(chunks_dict: dict[str, dict]) -> None:
    chunks_file = settings.index_dir / "chunks.jsonl"
    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_file, "w") as f:
        for chunk_data in chunks_dict.values():
            f.write(json.dumps(chunk_data) + "\n")


def run_indexing(slug: str, rebuild: bool = False, embedder: Embedder | None = None) -> None:
    logger.info("Starting indexing pipeline for '%s'", slug)

    candidate = get_candidate_info(slug)
    blocks = load_blocks(slug)
    if not blocks:
        logger.warning("No blocks found for '%s'; skipping.", slug)
        return

    chunks = chunk_blocks(blocks, candidate)
    all_chunks_dict = load_all_chunks_from_disk()

    if rebuild:
        logger.info("Rebuilding index for '%s'", slug)
        delete_candidate(slug)
        keys_to_delete = [k for k, v in all_chunks_dict.items() if v["candidate"] == slug]
        for key in keys_to_delete:
            del all_chunks_dict[key]

    produced_ids = {c.chunk_id for c in chunks}
    stale_ids = [
        chunk_id
        for chunk_id, data in all_chunks_dict.items()
        if data["candidate"] == slug and chunk_id not in produced_ids
    ]
    if stale_ids:
        logger.info("Removing %d stale chunks for '%s'", len(stale_ids), slug)
        delete_chunks(stale_ids)
        for chunk_id in stale_ids:
            del all_chunks_dict[chunk_id]
        save_all_chunks_to_disk(all_chunks_dict)

    new_chunks = [c for c in chunks if c.chunk_id not in all_chunks_dict]

    if not new_chunks:
        logger.info("All %d chunks for '%s' are already indexed.", len(chunks), slug)
    else:
        logger.info("Encoding %d chunks for '%s'", len(new_chunks), slug)
        own_embedder = False
        if embedder is None:
            embedder = Embedder(model_name=settings.embed_model, fp16=True)
            own_embedder = True

        texts_to_embed = [c.embedding_text for c in new_chunks]
        embeddings = embedder.encode_documents(texts_to_embed)

        upsert_chunks(new_chunks, embeddings.tolist())

        for chunk in new_chunks:
            all_chunks_dict[chunk.chunk_id] = chunk.model_dump()

        save_all_chunks_to_disk(all_chunks_dict)

        if own_embedder:
            embedder.unload()

    candidate_chunks_dicts = [{"id": c.chunk_id, "text": c.text} for c in chunks]
    build_bm25_index(candidate_chunks_dicts, slug)
    logger.info("Indexing completed for '%s'", slug)
