import pickle
import re

from rank_bm25 import BM25Okapi

from democracia.settings import settings
from democracia.textutils import normalize

STOPWORDS = {
    "o",
    "a",
    "os",
    "as",
    "um",
    "uma",
    "uns",
    "umas",
    "de",
    "do",
    "da",
    "dos",
    "das",
    "em",
    "no",
    "na",
    "nos",
    "nas",
    "para",
    "por",
    "com",
    "sem",
    "e",
    "ou",
    "mas",
    "que",
    "se",
    "como",
    "é",
    "são",
    "foi",
    "foram",
    "ser",
    "seu",
    "sua",
    "seus",
    "suas",
    "meu",
    "minha",
    "este",
    "esta",
    "esse",
    "essa",
    "isso",
    "isto",
    "nós",
    "eles",
    "elas",
    "ele",
    "ela",
}


def tokenize(text: str) -> list[str]:
    norm = normalize(text)
    tokens = re.findall(r"\w+", norm)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def build_bm25_index(chunks: list[dict], candidate: str) -> None:
    tokenized_corpus = [tokenize(c["text"]) for c in chunks]
    chunk_ids = [c["id"] for c in chunks]

    bm25 = BM25Okapi(tokenized_corpus)

    index_path = settings.index_dir / f"bm25_{candidate}.pkl"
    index_path.parent.mkdir(parents=True, exist_ok=True)

    with open(index_path, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": chunk_ids}, f)


def query_bm25(query: str, candidate: str, k: int = 30) -> list[dict]:
    index_path = settings.index_dir / f"bm25_{candidate}.pkl"
    if not index_path.exists():
        return []

    with open(index_path, "rb") as f:
        data = pickle.load(f)

    bm25: BM25Okapi = data["bm25"]
    chunk_ids: list[str] = data["ids"]

    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    results = []
    for i in top_indices:
        if scores[i] > 0:
            results.append({"id": chunk_ids[i], "score": float(scores[i])})

    return results
