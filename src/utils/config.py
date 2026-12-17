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
        return bool(_get_secret_or_env("GEMINI_API_KEY"))

    @property
    def has_hf_token(self) -> bool:
        return bool(_get_secret_or_env("HF_TOKEN") or _get_secret_or_env("PYANNOTE_AUTH_TOKEN"))


def _get_secret_or_env(key: str, default: str = "") -> str:
    """Read config from os.environ first, then Streamlit st.secrets if available."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        secret_val = st.secrets.get(key, "")
        if secret_val is not None:
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def get_settings() -> AppSettings:
    """Load .env (if present) and return current AppSettings without exposing secrets."""
    load_env_file()
    return AppSettings(
        ai_provider=_get_secret_or_env("AI_PROVIDER", "auto").lower(),
        gemini_model=_get_secret_or_env("GEMINI_MODEL", "gemini-2.5-flash"),
        ollama_base_url=_get_secret_or_env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=_get_secret_or_env("OLLAMA_MODEL", "qwen3:4b"),
        max_upload_mb=int(_get_secret_or_env("MAX_UPLOAD_MB", "500") or "500"),
        ffmpeg_binary=_get_secret_or_env("FFMPEG_BINARY", ""),
    )


def get_gemini_api_key() -> str:
    """Read GEMINI_API_KEY strictly from environment or Streamlit secrets."""
    load_env_file()
    return _get_secret_or_env("GEMINI_API_KEY", "")


def get_hf_token() -> str:
    """Read HuggingFace / pyannote auth token strictly from environment or secrets."""
    load_env_file()
    return _get_secret_or_env("HF_TOKEN") or _get_secret_or_env("PYANNOTE_AUTH_TOKEN")
