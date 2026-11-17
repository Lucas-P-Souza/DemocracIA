import gc

import torch
from sentence_transformers import CrossEncoder

from democracia.schemas import RetrievedChunk
from democracia.settings import settings

RERANK_MAX_LENGTH = 1024


def _resolve_device(device: str | None) -> str:
    if device is not None:
        if device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return device
    if settings.device_policy == "cpu_retrieval" or not torch.cuda.is_available():
        return "cpu"
    return "cuda"


class Reranker:
    def __init__(self, model_name: str, device: str | None = None, fp16: bool = True) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.fp16 = fp16 and "cuda" in self.device
        self._model: CrossEncoder | None = None

    def _load(self) -> None:
        if self._model is None:
            model_kwargs = {}
            if self.fp16 and "cuda" in self.device:
                model_kwargs["torch_dtype"] = torch.float16

            try:
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    max_length=RERANK_MAX_LENGTH,
                    model_kwargs=model_kwargs,
                )
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.device = "cpu"
                self.fp16 = False
                self._model = CrossEncoder(
                    self.model_name,
                    device="cpu",
                    max_length=RERANK_MAX_LENGTH,
                )

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def rerank(
        self, query: str, items: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        if not items:
            return []

        self._load()
        assert self._model is not None

        pairs = [(query, item.chunk.text) for item in items]
        try:
            scores = self._model.predict(pairs, batch_size=16, show_progress_bar=False)
        except torch.cuda.OutOfMemoryError:
            self.unload()
            self.device = "cpu"
            self.fp16 = False
            self._load()
            assert self._model is not None
            scores = self._model.predict(pairs, batch_size=16, show_progress_bar=False)

        for i, item in enumerate(items):
            item.rerank_score = float(scores[i])

        items.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        return items[:top_k]
