from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Protocol, TypeVar

import ollama
from pydantic import BaseModel

from democracia.settings import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """The LLM backend could not be reached or failed to produce a response."""


class LLMModelNotFoundError(LLMUnavailableError):
    """The LLM backend is running but does not have the requested model."""

    def __init__(self, model: str) -> None:
        super().__init__(f"Model '{model}' is not available on the LLM server.")
        self.model = model


class LLMClient(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        schema: type[T] | None = None,
        temperature: float = 0.0,
    ) -> str: ...


class OllamaClient:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.model = model or settings.llm_model
        self.client = ollama.Client(host=host, timeout=timeout or settings.ollama_timeout_seconds)

    def generate(
        self,
        messages: list[dict[str, str]],
        schema: type[T] | None = None,
        temperature: float = 0.0,
    ) -> str:
        options = {
            "temperature": temperature,
            "num_ctx": settings.ollama_num_ctx,
            "num_predict": 512,
            "seed": settings.seed,
        }
        format_param: Any = schema.model_json_schema() if schema else None

        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=messages,
                    format=format_param,
                    options=options,
                )
                content = response.message.content
                if content:
                    return content
                return '{"no_base": true, "statements": []}'
            except ollama.ResponseError as e:
                if e.status_code == 404:
                    raise LLMModelNotFoundError(self.model) from e
                last_error = e
                logger.warning("Ollama request attempt %d failed: %s", attempt + 1, e)
                time.sleep(1.0)
            except Exception as e:
                last_error = e
                logger.warning("Ollama request attempt %d failed: %s", attempt + 1, e)
                time.sleep(1.0)

        raise LLMUnavailableError(
            f"Ollama generation failed for model '{self.model}'. Verify that the server is running."
        ) from last_error


class GeminiClient:
    def __init__(self, model: str | None = None, cache_dir: Path | None = None) -> None:
        self.model = model or settings.gemini_model
        self.cache_dir = cache_dir or (settings.data_dir / "cache" / "llm")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai

                self._client = genai.Client()
            except Exception as e:
                raise LLMUnavailableError(
                    "Google GenAI client could not be initialized. "
                    "Ensure GEMINI_API_KEY is configured."
                ) from e
        return self._client

    def _cache_key(
        self,
        messages: list[dict[str, str]],
        schema: type[T] | None,
        temperature: float,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "schema": schema.model_json_schema() if schema else None,
            "temperature": temperature,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def generate(
        self,
        messages: list[dict[str, str]],
        schema: type[T] | None = None,
        temperature: float = 0.0,
    ) -> str:
        key = self._cache_key(messages, schema, temperature)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")

        client = self._get_client()
        prompt_parts: list[str] = []
        for msg in messages:
            prompt_parts.append(f"{msg['role'].upper()}:\n{msg['content']}\n")
        full_prompt = "\n".join(prompt_parts)

        config: dict[str, Any] = {"temperature": temperature}
        if schema:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = schema

        backoff = 2.0
        for attempt in range(4):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=full_prompt,
                    config=config,
                )
                text = response.text or "{}"
                cache_file.write_text(text, encoding="utf-8")
                return text
            except Exception as e:
                if attempt == 3:
                    raise LLMUnavailableError(f"Gemini API call failed after retries: {e}") from e
                time.sleep(backoff)
                backoff *= 2.0

        return "{}"


class FakeLLMClient:
    def __init__(
        self,
        responses: list[str] | None = None,
        synthesize_from_context: bool = False,
    ) -> None:
        self.responses: list[str] = list(responses or [])
        self.synthesize_from_context = synthesize_from_context
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        schema: type[T] | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append(messages)
        if self.responses:
            return self.responses.pop(0)

        if self.synthesize_from_context and messages:
            import re

            content = messages[-1].get("content", "")
            match = re.search(r"\[chunk_id=([a-zA-Z0-9_]+)[^\]]*\]\n([^\n]+)", content)
            if match:
                chunk_id = match.group(1)
                first_line = match.group(2).strip()
                if len(first_line) >= 25:
                    excerpt = first_line[:40]
                    payload = {
                        "no_base": False,
                        "statements": [
                            {
                                "text": "Proposta governamental constante no plano oficial.",
                                "citations": [
                                    {
                                        "chunk_id": chunk_id,
                                        "literal_excerpt": excerpt,
                                    }
                                ],
                            }
                        ],
                    }
                    return json.dumps(payload)

        return json.dumps({"no_base": True, "statements": []})


def get_llm_client(component: str | None = None, model: str | None = None) -> LLMClient:
    provider = settings.llm_provider
    if component and component in settings.llm_provider_by_component:
        provider = settings.llm_provider_by_component[component]

    if provider == "gemini":
        return GeminiClient(model=model)
    return OllamaClient(model=model)
