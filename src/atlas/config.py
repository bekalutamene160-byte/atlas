"""
ATLAS configuration.

Single source of truth for all settings. Type-safe, environment-driven,
with safe defaults that allow the application to start in mock mode
without any external dependencies.

Architecture decision: every other module reads from `settings`. No module
reads environment variables directly. This centralizes configuration and
makes the application testable — tests can construct a custom Settings
instance and pass it in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All ATLAS configuration. Loaded from environment variables or .env file.

    Every field has a default that allows the app to start in mock mode.
    Set ATLAS_LLM_PROVIDER=groq and ATLAS_GROQ_API_KEY=... to use real models.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ATLAS_",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # ignore unknown env vars (useful for docker-compose)
    )

    # --- Provider Selection ---
    llm_provider: Literal["groq", "mock"] = "mock"
    embedding_provider: Literal["hf", "local", "jina", "mock"] = "mock"

    # --- Groq (LLM) ---
    groq_api_key: str = ""
    groq_planner_model: str = "openai/gpt-oss-20b"
    groq_synthesizer_model: str = "openai/gpt-oss-120b"
    # 8B models are NOT reliable enough for the critic schema (verified in
    # eval: the ambiguous case failed with llama-3.1-8b-instant). 20B is the
    # minimum reliable critic model.
    groq_critic_model: str = "openai/gpt-oss-20b"

    # Per-request timeout for Groq API calls, and how many times to retry
    # TRANSIENT failures (timeouts / 5xx / connection resets). Rate-limit
    # (429) errors are never retried here — they carry a wait time instead.
    groq_request_timeout: float = Field(default=30.0, ge=1.0, le=120.0)
    groq_max_transient_retries: int = Field(default=2, ge=0, le=5)

    # --- Embeddings (Jina) ---
    jina_api_key: str = ""
    # jina-embeddings-v2-base-en produces 768-dim vectors. This MUST match
    # the dimensionality of the vectors already stored in data/atlas.db —
    # if you change the embedding model, re-run ingestion.
    embedding_dimensions: int = 768

    # --- Agent Bounds ---
    max_agent_steps: int = Field(default=8, ge=1, le=50)
    # 45s keeps the worst-case /chat response (~1 fast retry + overhead)
    # below Render's proxy timeout, so users stop seeing gateway timeouts.
    run_timeout_seconds: float = Field(default=45.0, ge=1.0, le=600.0)
    max_tokens_per_run: int = Field(default=30_000, ge=1000, le=1_000_000)
    max_tool_calls: int = Field(default=12, ge=1, le=50)
    stuck_window: int = Field(default=3, ge=2, le=10)

    # --- Retrieval ---
    chunk_size: int = Field(default=800, ge=100, le=10_000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    min_similarity: float = Field(default=0.35, ge=0.0, le=1.0)

    # --- Storage ---
    # Optional base data directory (env: ATLAS_DATA_DIR). When set, db_path
    # and corpus_path resolve underneath it unless they were ALSO set
    # explicitly — this makes the app independent of the process working
    # directory (render.yaml sets ATLAS_DATA_DIR=/app/data for exactly this
    # reason; previously the variable was silently ignored because no
    # Settings field read it).
    data_dir: Optional[str] = None
    db_path: str = "./data/atlas.db"
    corpus_path: str = "./data/corpus"
    logs_path: str = "./logs"

    @model_validator(mode="after")
    def _apply_data_dir(self) -> "Settings":
        """Fold data_dir into the concrete paths (unless overridden).

        Only rewrites paths that were NOT explicitly provided, so
        Settings(db_path="...") from tests or ATLAS_DB_PATH from the
        environment always wins over the data_dir default.
        """
        if self.data_dir:
            base = Path(self.data_dir)
            if "db_path" not in self.model_fields_set:
                self.db_path = str(base / "atlas.db")
            if "corpus_path" not in self.model_fields_set:
                self.corpus_path = str(base / "corpus")
        return self

    # --- API ---
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # --- Security (Phase 3) ---
    # Per-client request limit per window; 0 disables rate limiting.
    # 5/min matches the cost profile: each query burns 10-18k Groq
    # tokens, so one client looping the endpoint could otherwise drain
    # the 200k TPD free-tier quota in a dozen requests.
    rate_limit_per_minute: int = Field(default=5, ge=0, le=1000)
    rate_limit_window_seconds: float = Field(default=60.0, ge=1.0, le=3600.0)

    def is_mock_mode(self) -> bool:
        """True if both LLM and embeddings are in mock mode (no internet needed)."""
        return self.llm_provider == "mock" and self.embedding_provider == "mock"


# Single module-level instance. This is the ONLY global in the project.
# Tests construct their own Settings instances; production uses this one.
settings = Settings()
