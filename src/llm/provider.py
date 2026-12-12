"""Interchangeable LLM provider abstraction for Gemini API and local Ollama."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import requests

from src.utils.config import get_gemini_api_key, get_logger, get_settings

logger = get_logger(__name__)


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider fails, hits rate limits, or is misconfigured."""


class BaseLLMProvider(ABC):
    """Abstract base class for AI coaching providers."""

    provider_name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def is_available(self) -> Dict[str, Any]:
        """Return availability status without throwing."""

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        """Generate text (or JSON string) from prompt."""


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API provider reading GEMINI_API_KEY strictly from env."""

    provider_name = "gemini"

    def __init__(
        self,
        model: Optional[str] = None,
        max_retries: int = 3,
        timeout_s: int = 60,
    ) -> None:
        settings = get_settings()
        super().__init__(model=model or settings.gemini_model)
        self.max_retries = max_retries
        self.timeout_s = timeout_s

    def is_available(self) -> Dict[str, Any]:
        key = get_gemini_api_key()
        if not key:
            return {
                "available": False,
                "provider": self.provider_name,
                "model": self.model,
                "reason": "GEMINI_API_KEY is not set in environment or .env.",
            }
        return {
            "available": True,
            "provider": self.provider_name,
            "model": self.model,
            "reason": "API key configured in environment.",
        }

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        api_key = get_gemini_api_key()
        if not api_key:
            raise LLMProviderError(
                "GEMINI_API_KEY is missing. Set it in your .env file or system environment."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={api_key}"
        )
        gen_config: Dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        last_err = ""
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_s)
                if resp.status_code == 429:
                    wait_s = min(16, 2 ** (attempt + 1))
                    logger.warning("Gemini rate limit (429); retrying in %ss...", wait_s)
                    time.sleep(wait_s)
                    last_err = "Gemini API rate limit exceeded (HTTP 429)."
                    continue
                if resp.status_code in {401, 403}:
                    raise LLMProviderError(
                        "Gemini API authentication failed (HTTP 401/403). Verify GEMINI_API_KEY."
                    )
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    raise LLMProviderError("Gemini returned no candidates.")
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                if not text:
                    raise LLMProviderError("Gemini returned an empty response.")
                return text
            except LLMProviderError:
                raise
            except requests.Timeout:
                last_err = f"Gemini API request timed out after {self.timeout_s}s."
            except requests.RequestException as exc:
                last_err = f"Gemini API request error: {exc}"
                if attempt < self.max_retries - 1:
                    time.sleep(1.5 * (attempt + 1))

        raise LLMProviderError(last_err or "Gemini API request failed.")


class OllamaProvider(BaseLLMProvider):
    """Local Ollama HTTP provider for 3B-4B quantized models (offline-capable)."""

    provider_name = "ollama"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: int = 180,
    ) -> None:
        settings = get_settings()
        super().__init__(model=model or settings.ollama_model)
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout_s = timeout_s

    def list_local_models(self) -> List[str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            models = resp.json().get("models", [])
            return [str(m.get("name", "")) for m in models if m.get("name")]
        except Exception:
            return []

    def select_best_installed_model(self, names: List[str]) -> Optional[str]:
        """Pick the strongest locally installed chat/reasoning model when default isn't exact."""
        if not names:
            return None
        for n in names:
            if n == self.model or n.startswith(f"{self.model}:"):
                return n
        preferences = ["qwen3", "qwen2.5", "gemma3", "llama3", "mistral", "phi"]
        non_coder = [n for n in names if "coder" not in n.lower()]
        for pref in preferences:
            for n in non_coder:
                if pref in n.lower():
                    return n
        return non_coder[0] if non_coder else names[0]

    def find_vision_model(self) -> Optional[str]:
        """Return an installed local Ollama vision model (e.g., gemma3:4b, llava) if available."""
        names = self.list_local_models()
        vision_hints = ("gemma3", "llava", "qwen2.5vl", "qwen3-vl", "minicpm-v", "llama3.2-vision")
        for n in names:
            if any(h in n.lower() for h in vision_hints):
                return n
        return None

    def is_available(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            names = [str(m.get("name", "")) for m in resp.json().get("models", [])]
            has_model = any(
                n == self.model or n.startswith(f"{self.model}:") for n in names
            )
            if not has_model:
                return {
                    "available": False,
                    "provider": self.provider_name,
                    "model": self.model,
                    "installed_models": names,
                    "reason": (
                        f"Ollama is running, but model '{self.model}' is not pulled. "
                        f"Run: ollama pull {self.model}"
                    ),
                }
            return {
                "available": True,
                "provider": self.provider_name,
                "model": self.model,
                "installed_models": names,
                "reason": "Ollama server and model ready locally.",
            }
        except Exception as exc:
            return {
                "available": False,
                "provider": self.provider_name,
                "model": self.model,
                "installed_models": [],
                "reason": (
                    f"Ollama server is unreachable at {self.base_url} ({exc}). "
                    "Start Ollama and pull a 3B-4B model (e.g. `ollama pull qwen3:4b`)."
                ),
            }

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        status = self.is_available()
        if not status["available"]:
            raise LLMProviderError(status["reason"])

        payload: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "keep_alive": "30s",
            "options": {
                "temperature": temperature,
                "num_ctx": 4096,
                "num_predict": 1400,
            },
            "messages": [],
        }
        if system_prompt:
            payload["messages"].append({"role": "system", "content": system_prompt})
        payload["messages"].append({"role": "user", "content": prompt})
        if json_mode:
            payload["format"] = "json"
        if json_mode or "qwen3" in self.model.lower():
            # Disable extended thinking tokens so Qwen3 returns fast, structured JSON
            payload["think"] = False

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_s,
            )
            if resp.status_code == 400 and "think" in payload:
                payload.pop("think", None)
                resp = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_s,
                )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("message", {}).get("content", "")).strip()
            if not text:
                raise LLMProviderError("Ollama returned an empty response.")
            return text
        except LLMProviderError:
            raise
        except requests.Timeout as exc:
            raise LLMProviderError(
                f"Ollama timed out after {self.timeout_s}s for model '{self.model}'."
            ) from exc
        except requests.RequestException as exc:
            raise LLMProviderError(f"Ollama inference failed: {exc}") from exc


def create_llm_provider(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Optional[BaseLLMProvider]:
    """Instantiate configured LLM provider ('gemini', 'ollama', 'auto', or 'off')."""
    settings = get_settings()
    choice = (provider_name or settings.ai_provider or "auto").strip().lower()

    if choice in {"off", "none", "disabled"}:
        return None
    if choice == "gemini":
        return GeminiProvider(model=model_name)
    if choice == "ollama":
        return OllamaProvider(model=model_name)
    if choice == "auto":
        if get_gemini_api_key():
            return GeminiProvider(model=model_name)
        ollama = OllamaProvider(model=model_name)
        avail = ollama.is_available()
        if avail.get("available"):
            return ollama
        # Auto-pick best installed local chat model (e.g., qwen3:4b / gemma3:4b)
        best = ollama.select_best_installed_model(avail.get("installed_models", []))
        if best and not model_name:
            return OllamaProvider(model=best)
        return None
    raise ValueError(f"Unsupported AI provider '{choice}'. Choose auto, gemini, ollama, or off.")


def parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Safely parse JSON from an LLM response, stripping think tags and code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise
