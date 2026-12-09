from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    raw_data_directory: Path = Path("data/raw")
    parsed_data_directory: Path = Path("data/parsed")

    maximum_pdf_size_mb: int = 100

    embedding_model_name: str = "BAAI/bge-m3"
    maximum_chunk_tokens: int = 512
    embedding_batch_size: int = 4
    embedding_device: Literal["auto", "cpu", "cuda"] = "cuda"

    generation_model_name: Literal["qwen2.5:3b", "qwen2.5:0.5b"] = "qwen2.5:3b"
    ollama_url: str = "http://127.0.0.1:11434"
    generation_context_tokens: int = Field(default=2048, ge=1024, le=8192)
    generation_max_new_tokens: int = Field(default=256, ge=64, le=1024)
    generation_timeout_seconds: int = Field(default=120, ge=1, le=600)

    qdrant_mode: Literal["local", "server"] = "local"
    qdrant_local_path: Path = Path("data/qdrant")
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "due_diligence_chunks"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("ollama_url")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Ollama must use an HTTP loopback IP without a path."
            )
        if parsed.port is None or not 1 <= parsed.port <= 65535:
            raise ValueError("Specify a valid Ollama port.")
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_generation_budget(self) -> "Settings":
        if (
            self.generation_max_new_tokens + 640
            > self.generation_context_tokens
        ):
            raise ValueError(
                "Generation context must reserve space for evidence."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return one cached application settings object."""

    return Settings()


class WorkspaceSettings(BaseSettings):
    workspace_root: Path = Path("data/workspace")
    maximum_pending_jobs: int = Field(default=20, ge=1, le=100)
    idle_timeout_seconds: int = Field(default=1800, ge=60)
    session_timeout_seconds: int = Field(default=28800, ge=60)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_UI_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("workspace_root")
    @classmethod
    def resolve_root(cls, value: Path) -> Path:
        return value.expanduser().resolve()
