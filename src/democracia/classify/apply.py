from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from democracia.classify.dataset import load_indexed_chunks, load_theme_taxonomy
from democracia.classify.model import load_heads
from democracia.classify.train import create_synthetic_training_data, train_classifier_heads
from democracia.indexing.embed import Embedder
from democracia.indexing.store import get_client, get_collection, update_chunks_metadata
from democracia.schemas import Chunk
from democracia.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)


def apply_classification(
    candidate_slug: str | None = None,
    model_path: Path | None = None,
    embedder: Embedder | None = None,
) -> int:
    if model_path is None:
        model_path = PROJECT_ROOT / "data" / "models" / "heads.pt"

    taxonomy = load_theme_taxonomy()
    theme_to_idx = {tid: idx for idx, tid in enumerate(taxonomy.keys())}
    idx_to_theme = {idx: tid for tid, idx in theme_to_idx.items()}

    if not model_path.exists():
        logger.info("Model weights not found at %s. Initializing baseline heads.", model_path)
        embeddings, theme_labels, proposal_labels = create_synthetic_training_data(
            num_themes=len(theme_to_idx)
        )
        theme_head, proposal_head, _ = train_classifier_heads(
            embeddings, theme_labels, proposal_labels, theme_to_idx, output_path=model_path
        )
    else:
        theme_head, proposal_head, loaded_map = load_heads(model_path)
        if loaded_map:
            idx_to_theme = {idx: tid for tid, idx in loaded_map.items()}

    all_chunks = load_indexed_chunks(candidate_slug=None)
    if not all_chunks:
        logger.warning("No chunks found in chunks.jsonl to classify.")
        return 0

    target_chunks = [
        c for c in all_chunks if candidate_slug is None or c.candidate == candidate_slug
    ]
    if not target_chunks:
        return 0

    client = get_client()
    collection = get_collection(client)

    target_ids = [c.chunk_id for c in target_chunks]
    id_to_embedding: dict[str, list[float]] = {}
    batch_size = 1000
    for i in range(0, len(target_ids), batch_size):
        batch_ids = target_ids[i : i + batch_size]
        res = collection.get(ids=batch_ids, include=["embeddings"])
        docs_embeddings = res.get("embeddings")
        if docs_embeddings is not None and len(docs_embeddings) > 0:
            for cid, emb in zip(res["ids"], docs_embeddings, strict=False):
                id_to_embedding[cid] = emb

    missing_chunks = [c for c in target_chunks if c.chunk_id not in id_to_embedding]
    own_embedder = False
    if missing_chunks:
        if embedder is None:
            embedder = Embedder(settings.embed_model, fp16=True)
            own_embedder = True
        texts_to_embed = [c.embedding_text or c.text for c in missing_chunks]
        encoded = embedder.encode_documents(texts_to_embed, batch_size=32)
        for c, emb in zip(missing_chunks, encoded.tolist(), strict=False):
            id_to_embedding[c.chunk_id] = emb

    ordered_embeddings = [id_to_embedding[c.chunk_id] for c in target_chunks]
    embeddings_np = np.array(ordered_embeddings, dtype=np.float32)
    embeddings_tensor = torch.tensor(embeddings_np, dtype=torch.float32)

    with torch.no_grad():
        theme_probs = theme_head.predict_proba(embeddings_tensor).numpy()
        prop_probs = proposal_head.predict_proba(embeddings_tensor).squeeze(-1).numpy()

    chunk_map: dict[str, Chunk] = {c.chunk_id: c for c in all_chunks}

    for idx, c in enumerate(target_chunks):
        t_probs = theme_probs[idx]
        best_theme_idx = int(np.argmax(t_probs))
        c.theme = idx_to_theme.get(best_theme_idx, "others")
        c.theme_score = float(t_probs[best_theme_idx])

        p_score = float(prop_probs[idx])
        c.proposal_score = p_score
        c.is_proposal = bool(p_score >= 0.5)

        chunk_map[c.chunk_id] = c

    chunks_path = settings.index_dir / "chunks.jsonl"
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunk_map.values():
            f.write(c.model_dump_json() + "\n")

    update_chunks_metadata(target_chunks)

    if own_embedder and embedder is not None:
        embedder.unload()

    logger.info("Successfully classified and updated %d chunks.", len(target_chunks))
    return len(target_chunks)
