"""Environment configuration and structured logging for AI Meeting Coach."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    target = env_path or Path(".env")
    if not target.is_file():
        return

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=target, override=False)
        return
    except Exception:
        pass

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with concise timestamps."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@dataclass(frozen=True)
class AppSettings:
    """Runtime configuration resolved strictly from environment variables."""

    ai_provider: str
    gemini_model: str
    ollama_base_url: str
    ollama_model: str
    max_upload_mb: int
    ffmpeg_binary: str

    @property
    def has_gemini_key(self) -> bool:
        return bool(os.environ.get("GEMINI_API_KEY", "").strip())

    @property
    def has_hf_token(self) -> bool:
        return bool(
            (
                os.environ.get("HF_TOKEN")
                or os.environ.get("PYANNOTE_AUTH_TOKEN")
                or ""
            ).strip()
        )


def get_settings() -> AppSettings:
    """Load .env (if present) and return current AppSettings without exposing secrets."""
    load_env_file()
    return AppSettings(
        ai_provider=os.environ.get("AI_PROVIDER", "auto").strip().lower(),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        ollama_model=os.environ.get("OLLAMA_MODEL", "qwen3:4b").strip(),
        max_upload_mb=int(os.environ.get("MAX_UPLOAD_MB", "500")),
        ffmpeg_binary=os.environ.get("FFMPEG_BINARY", "").strip(),
    )


def get_gemini_api_key() -> str:
    """Read GEMINI_API_KEY strictly from environment (never hardcoded or sent to frontend)."""
    load_env_file()
    return os.environ.get("GEMINI_API_KEY", "").strip()


def get_hf_token() -> str:
    """Read HuggingFace / pyannote auth token strictly from environment."""
    load_env_file()
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("PYANNOTE_AUTH_TOKEN")
        or ""
    ).strip()
