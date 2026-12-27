"""
Central configuration for PrePro Auto.

All settings are read from environment variables (or a .env file).
Sensible defaults are provided so the app runs even without Docker:
  - DATABASE_URL defaults to a local SQLite file
  - storage defaults to the local filesystem instead of MinIO/S3

In production (Docker / cloud) you override these via environment variables.
"""

from functools import lru_cache
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Tells pydantic to read a .env file if present, ignore unknown keys.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── App ────────────────────────────────────────────────
    APP_NAME: str = "PrePro Auto"
    APP_VERSION: str = "4.1.1"  # Keep aligned with the release in pyproject.toml.
    APP_ENV: str = "local"          # local | docker | production
    DEBUG: bool = Field(False, validation_alias=AliasChoices("PREPRO_AUTO_DEBUG", "DEBUG"))
    API_PREFIX: str = "/api/v1"

    # ── Database ───────────────────────────────────────────
    # Default: a SQLite file in the project root (works with zero setup).
    # Docker override example:
    #   postgresql+psycopg2://prepro_auto:prepro_auto@db:5432/prepro_auto
    DATABASE_URL: str = "sqlite:///./prepro_auto.db"

    # ── Redis (Celery broker + result backend) ─────────────
    REDIS_URL: str = "redis://localhost:6379/0"

    # ── Object storage ─────────────────────────────────────
    # STORAGE_BACKEND = "local" uses the filesystem (no MinIO needed).
    # STORAGE_BACKEND = "s3" uses MinIO/AWS S3 with the settings below.
    STORAGE_BACKEND: str = "local"
    LOCAL_STORAGE_DIR: str = "./storage"

    S3_ENDPOINT_URL: str = "http://localhost:9000"   # MinIO endpoint
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin"
    S3_BUCKET: str = "prepro_auto"
    S3_REGION: str = "us-east-1"

    # ── Upload limits ──────────────────────────────────────
    # MAX_UPLOAD_MB is a HARD ceiling. The *effective* limit is the smaller of
    # this and a safe fraction of the machine's available RAM, because the engine
    # loads the whole dataframe into memory (pandas needs roughly 2-10x the file
    # size in RAM). See effective_max_upload_bytes below.
    MAX_UPLOAD_MB: int = 2048           # 2 GB hard ceiling (realistic for in-memory)
    # Fraction of *available* RAM a single upload's raw bytes may occupy. With the
    # ~2-10x pandas expansion factor, 0.15 keeps total usage within safe bounds.
    UPLOAD_RAM_FRACTION: float = 0.15
    # Floor so the limit is never absurdly small on a busy machine.
    MIN_EFFECTIVE_UPLOAD_MB: int = 100
    ALLOWED_EXTENSIONS: str = "csv,tsv,txt,parquet,pq,xlsx,xls,xlsm,json,jsonl,ndjson,feather"

    # ── TimesFM (optional zero-shot forecasting; `pip install "prepro-auto[timesfm]"`) ──
    # The checkpoint and its pinned commit: recorded on every result so an
    # upstream update can never change a forecast unnoticed. Leave the
    # revision empty to take the cached snapshot (the result then names the
    # commit that actually loaded).
    TIMESFM_MODEL_ID: str = "google/timesfm-2.5-200m-pytorch"
    TIMESFM_REVISION: str = ""
    TIMESFM_CACHE_DIR: str = ""       # empty = the Hugging Face default cache
    TIMESFM_OFFLINE: bool = False     # load with local_files_only (air-gapped plants)
    TIMESFM_COMPILE: bool = False     # torch.compile needs a C++ toolchain on Windows
    TIMESFM_MAX_CONTEXT: int = 0      # 0 = 16,384 on a GPU, 4,096 on a CPU
    TIMESFM_BATCH_SIZE: int = 8       # per-core batch for one forecast() call

    # ── LLM (optional) ─────────────────────────────────────
    # LLM_PROVIDER selects the backend: "groq" | "openai" | "anthropic" | "" (disabled).
    # Leave empty to run fully offline (dictionary fallback).
    LLM_PROVIDER: str = ""

    # Groq (OpenAI-compatible; great for free/cheap testing)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    # OpenAI / GPT (widely used, strong quality)
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"

    # Anthropic Claude (recommended for production quality)
    ANTHROPIC_API_KEY: str = ""
    LLM_MODEL: str = "claude-sonnet-4-20250514"

    # Google Gemini
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-1.5-flash"

    # Mistral (OpenAI-compatible API)
    MISTRAL_API_KEY: str = ""
    MISTRAL_MODEL: str = "mistral-small-latest"

    LLM_MAX_SAMPLE_VALUES: int = 8   # sample values sent to LLM per column

    # ── AI privacy controls ────────────────────────────────
    # When True (default), sample values sent to the LLM for columns that look
    # like PII (emails, phones, IDs, names, etc.) are masked before they leave
    # the machine. Set False only if you fully trust your provider with raw data.
    LLM_MASK_PII: bool = True
    # When True, send NO raw cell values at all — only column names, dtypes, and
    # aggregate descriptors. Maximum privacy; slightly reduces AI suggestion
    # quality. Off by default.
    LLM_SEND_VALUES: bool = True

    @field_validator("DEBUG", mode="before")
    @classmethod
    def _parse_debug_mode(cls, value):
        """Accept conventional build-mode labels inherited from notebook hosts.

        Preserve standard boolean parsing and reject unrelated misspellings.
        PREPRO_AUTO_DEBUG gives callers an app-specific switch instead of
        changing another tool's generic DEBUG variable.
        """
        if isinstance(value, str):
            mode = value.strip().casefold()
            if mode in {"release", "production", "prod"}:
                return False
            if mode in {"debug", "development", "dev"}:
                return True
            return mode
        return value

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                   dotenv_settings, file_secret_settings):
        """DEBUG has two names. Each source gives it under one name (inside a
        source PREPRO_AUTO_DEBUG wins over DEBUG) before the sources are merged,
        so the usual order holds: arguments, then the environment, then .env.
        Merged under both names, the first name would win wherever it came from."""
        def one_name(source):
            def read():
                data = dict(source())
                if "PREPRO_AUTO_DEBUG" in data or "prepro_auto_debug" in data:
                    v = data.pop("PREPRO_AUTO_DEBUG", data.pop("prepro_auto_debug", None))
                    data.pop("DEBUG", None)
                    data.pop("debug", None)
                    data["DEBUG"] = v
                return data
            return read
        return (init_settings, one_name(env_settings), one_name(dotenv_settings), file_secret_settings)

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {e.strip().lower() for e in self.ALLOWED_EXTENSIONS.split(",")}

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @property
    def effective_max_upload_mb(self) -> int:
        """
        The real, honest upload limit, computed from the machine's available RAM
        by app.core.memory. This is the STREAMABLE ceiling — the size at which
        profiling/scaling/encoding/filter operations work. Heavy in-memory steps
        (KNN/MICE/IsolationForest) have a separate, lower limit reported by the
        memory module and surfaced to the user when relevant.
        """
        from app.core.memory import estimate_limits
        return estimate_limits()["effective_max_mb"]

    @property
    def memory_limits(self) -> dict:
        """Full memory-aware limit breakdown (streamable vs heavy) for this machine."""
        from app.core.memory import estimate_limits
        return estimate_limits()

    @property
    def effective_max_upload_bytes(self) -> int:
        return self.effective_max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so we parse the environment only once."""
    return Settings()


settings = get_settings()
