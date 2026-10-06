import gc

import torch
from sentence_transformers import CrossEncoder

from democracia.schemas import RetrievedChunk


class Reranker:
    def __init__(self, model_name: str, device: str = "cuda", fp16: bool = True) -> None:
        self.model_name = model_name
        self.device = device
        self.fp16 = fp16
        self._model: CrossEncoder | None = None

    def _load(self) -> None:
        if self._model is None:
            model_kwargs = {}
            if self.fp16 and "cuda" in self.device:
                model_kwargs["torch_dtype"] = torch.float16

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,
                model_kwargs=model_kwargs,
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
        scores = self._model.predict(pairs, show_progress_bar=False)

        for i, item in enumerate(items):
            item.rerank_score = float(scores[i])

        items.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        return items[:top_k]
