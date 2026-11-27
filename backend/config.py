"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = Path(__file__).resolve().parents[1]
if (ROOT_DIR / ".env").exists():
    load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool) -> bool:
    """Parse an environment variable string into a boolean."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, name: str) -> int:
    """Parse an environment variable string into an integer with validation."""
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {value!r}") from exc


def _parse_csv(value: str | None, default: list[str]) -> list[str]:
    """Parse a comma-separated environment variable into a list of strings."""
    if value is None or not value.strip():
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Typed application settings sourced from environment variables."""

    app_name: str = "Rapid Knowledge Internalization API"
    app_version: str = "0.1.0"
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    mongodb_uri: str = field(
        default_factory=lambda: os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    )
    mongodb_database: str = field(
        default_factory=lambda: os.getenv(
            "MONGODB_DATABASE", "rapid_knowledge_internalization"
        )
    )

    upload_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("UPLOAD_DIR", "storage/uploads"))
    )
    processed_dir: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("PROCESSED_DIR", "storage/processed")
        )
    )
    max_file_size_mb: int = field(
        default_factory=lambda: _parse_int(
            os.getenv("MAX_FILE_SIZE_MB"), 50, "MAX_FILE_SIZE_MB"
        )
    )

    chunk_size: int = field(
        default_factory=lambda: _parse_int(os.getenv("CHUNK_SIZE"), 1000, "CHUNK_SIZE")
    )
    chunk_overlap: int = field(
        default_factory=lambda: _parse_int(
            os.getenv("CHUNK_OVERLAP"), 200, "CHUNK_OVERLAP"
        )
    )

    tesseract_cmd: str = field(default_factory=lambda: os.getenv("TESSERACT_CMD", ""))
    ocr_enabled: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("OCR_ENABLED"), True)
    )

    cors_origins: list[str] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("CORS_ORIGINS"),
            [
                "http://localhost:3000",
                "http://localhost:5173",
                "http://127.0.0.1:3000",
                "http://127.0.0.1:5173",
            ],
        )
    )

    def __post_init__(self) -> None:
        """Validate configuration invariants after initialization."""
        if self.max_file_size_mb <= 0:
            raise ValueError("MAX_FILE_SIZE_MB must be greater than 0.")
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0.")
        if self.chunk_overlap < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    @property
    def max_file_size_bytes(self) -> int:
        """Return maximum allowed upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024


def _resolve_path(raw_path: str) -> Path:
    """Resolve relative paths against the backend base directory."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (BASE_DIR / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
