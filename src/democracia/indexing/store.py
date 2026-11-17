from collections.abc import Sequence

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings

from democracia.schemas import Chunk
from democracia.settings import settings


def get_client() -> ClientAPI:
    chroma_path = settings.index_dir / "chroma"
    chroma_path.parent.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection(client: ClientAPI) -> chromadb.Collection:
    return client.get_or_create_collection(
        name="plans",
        metadata={"hnsw:space": "cosine"},
    )


def _prepare_metadata(chunk: Chunk) -> dict:
    meta: dict[str, str | int | float | bool] = {
        "candidate": chunk.candidate,
        "party": chunk.party,
        "start_page": chunk.start_page,
        "end_page": chunk.end_page,
        "section_path": chunk.section_path or "",
        "chunk_type": chunk.chunk_type,
        "token_count": chunk.token_count,
    }

    if chunk.theme is not None:
        meta["theme"] = chunk.theme
    if chunk.theme_score is not None:
        meta["theme_score"] = float(chunk.theme_score)
    if chunk.is_proposal is not None:
        meta["is_proposal"] = bool(chunk.is_proposal)
    if chunk.proposal_score is not None:
        meta["proposal_score"] = float(chunk.proposal_score)

    return meta


def upsert_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    client = get_client()
    collection = get_collection(client)

    ids = [c.chunk_id for c in chunks]
    documents = [c.text for c in chunks]
    metadatas = [_prepare_metadata(c) for c in chunks]

    batch_size = 5000
    for i in range(0, len(chunks), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],  # type: ignore[arg-type]
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],  # type: ignore[arg-type]
        )


def update_chunks_metadata(chunks: list[Chunk]) -> None:
    client = get_client()
    collection = get_collection(client)

    ids = [c.chunk_id for c in chunks]
    metadatas = [_prepare_metadata(c) for c in chunks]

    batch_size = 5000
    for i in range(0, len(chunks), batch_size):
        collection.update(
            ids=ids[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],  # type: ignore[arg-type]
        )


def query_dense(
    embedding: Sequence[float], candidate: str | None = None, k: int = 30
) -> list[dict]:
    client = get_client()
    collection = get_collection(client)

    where = {"candidate": candidate} if candidate else None
    results = collection.query(
        query_embeddings=[embedding],
        n_results=k,
        where=where,  # type: ignore[arg-type]
        include=["metadatas", "documents", "distances"],
    )

    if not results["ids"] or not results["ids"][0]:
        return []

    ids = results["ids"][0]
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    out = []
    for idx, doc, meta, dist in zip(ids, docs, metas, distances, strict=False):
        out.append(
            {
                "id": idx,
                "text": doc,
                "metadata": meta,
                "distance": dist,
                "score": 1.0 - dist,
            }
        )
    return out


def get_chunks_by_ids(chunk_ids: list[str]) -> list[dict]:
    client = get_client()
    collection = get_collection(client)

    results = collection.get(
        ids=chunk_ids,
        include=["metadatas", "documents"],
    )

    docs = results["documents"] or []
    metas = results["metadatas"] or []

    out = []
    for idx, doc, meta in zip(results["ids"], docs, metas, strict=False):
        out.append(
            {
                "id": idx,
                "text": doc,
                "metadata": meta,
            }
        )
    return out


def delete_candidate(candidate: str) -> None:
    client = get_client()
    collection = get_collection(client)
    collection.delete(where={"candidate": candidate})


def delete_chunks(chunk_ids: Sequence[str]) -> None:
    if not chunk_ids:
        return
    client = get_client()
    collection = get_collection(client)
    collection.delete(ids=list(chunk_ids))
