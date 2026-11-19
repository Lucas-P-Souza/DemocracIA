import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).parent.parent.parent


class Settings(BaseSettings):
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b-instruct"
    comparator_model: str = "qwen2.5:7b-instruct"
    ollama_num_ctx: int = 8192
    ollama_timeout_seconds: float = 60.0
    # Kept well below the web client's 300 s abort: one in-flight Ollama call (two attempts
    # of ollama_timeout_seconds) may still finish after the budget runs out.
    chat_request_budget_seconds: float = 150.0
    chunk_target_tokens: int = 500
    chunk_max_tokens: int = 600
    chunk_overlap_ratio: float = 0.12
    retrieve_k_per_candidate: int = 15
    rerank_top_k_per_candidate: int = 4
    rrf_k: int = 60
    gate_threshold: float = 0.077
    topic_drift_threshold: float = 0.42
    comparator_context_k: int = 4
    comparator_retry_context_k: int = 4
    # None sends every cell to the model: the chat gate was calibrated on short questions and
    # blocks short bulleted plans; no_base plus literal verification decide instead.
    comparator_gate_threshold: float | None = None
    comparator_topic_drift_threshold: float = 0.40
    seed: int = 42

    api_cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    # Zero disables limiting. Applied per client address to the endpoints that cost LLM calls
    # or reveal game answers.
    api_rate_limit_requests: int = 30
    api_rate_limit_window_seconds: float = 60.0
    # Only enable behind a reverse proxy that appends the peer address to X-Forwarded-For;
    # otherwise any client could pick its own bucket by sending the header.
    api_trust_forwarded_for: bool = False

    device_policy: Literal["sequential", "cpu_retrieval"] = "sequential"
    llm_provider_by_component: dict[str, str] = {}
    gemini_model: str = "gemini-1.5-flash"

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def _split_cors_origins(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.lstrip().startswith("["):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        if isinstance(value, str):
            return json.loads(value)
        return value

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


settings = Settings()
