import gc

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from democracia.settings import settings

PROGRESS_BAR_MIN_TEXTS = 64


def _resolve_device(device: str | None) -> str:
    if device is not None:
        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return device
    if settings.device_policy == "cpu_retrieval" or not torch.cuda.is_available():
        return "cpu"
    return "cuda"


class Embedder:
    def __init__(self, model_name: str, device: str | None = None, fp16: bool = True) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.fp16 = fp16 and "cuda" in self.device
        self._model: SentenceTransformer | None = None

    def _load(self) -> None:
        if self._model is None:
            model_kwargs = {}
            if self.fp16 and "cuda" in self.device:
                model_kwargs["torch_dtype"] = torch.float16

            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    model_kwargs=model_kwargs,
                )
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.device = "cpu"
                self.fp16 = False
                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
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

        try:
            embeddings = self._model.encode(
                sorted_texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > PROGRESS_BAR_MIN_TEXTS,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        except torch.cuda.OutOfMemoryError:
            self.unload()
            self.device = "cpu"
            self.fp16 = False
            self._load()
            assert self._model is not None
            embeddings = self._model.encode(
                sorted_texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > PROGRESS_BAR_MIN_TEXTS,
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

        try:
            emb = self._model.encode(
                [text],
                batch_size=1,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        except torch.cuda.OutOfMemoryError:
            self.unload()
            self.device = "cpu"
            self.fp16 = False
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
