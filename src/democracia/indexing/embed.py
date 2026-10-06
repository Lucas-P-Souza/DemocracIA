import gc

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str, device: str = "cuda", fp16: bool = True) -> None:
        self.model_name = model_name
        self.device = device
        self.fp16 = fp16
        self._model: SentenceTransformer | None = None

    def _load(self) -> None:
        if self._model is None:
            model_kwargs = {}
            if self.fp16 and "cuda" in self.device:
                model_kwargs["torch_dtype"] = torch.float16

            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                model_kwargs=model_kwargs,
            )

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def encode_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.array([])

        self._load()
        assert self._model is not None

        lengths = [len(t) for t in texts]
        sorted_indices = np.argsort(lengths)
        sorted_texts = [texts[i] for i in sorted_indices]

        embeddings = self._model.encode(
            sorted_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        original_order = np.zeros(len(texts), dtype=int)
        for new_idx, old_idx in enumerate(sorted_indices):
            original_order[old_idx] = new_idx

        return embeddings[original_order]

    def encode_query(self, text: str) -> np.ndarray:
        self._load()
        assert self._model is not None

        emb = self._model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb[0]
