"""Express & Teach Better: Before/After delivery rewrite coach."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from src.utils.helpers import format_timestamp

FILLER_CLEANUP = re.compile(
    r"\b(?:um+|uh+|er+m?|ah+|you know|i mean|sort of|kind of|basically|literally)\b[,]?\s*",
    flags=re.IGNORECASE,
)

HEDGE_CLEANUP = re.compile(
    r"\b(?:maybe we should|we could probably|i guess we|kind of like|sort of like)\b",
    flags=re.IGNORECASE,
)


def generate_delivery_rewrites(
    segments: List[Dict[str, Any]],
    max_examples: int = 4,
) -> List[Dict[str, str]]:
    """Produce concrete Before -> After rewrites for filler-heavy or vague segments."""
    rewrites: List[Dict[str, str]] = []

    for seg in segments:
        original = str(seg.get("text", "")).strip()
        if len(original.split()) < 6:
            continue

        has_filler = bool(FILLER_CLEANUP.search(original))
        has_hedge = bool(HEDGE_CLEANUP.search(original))
        if not has_filler and not has_hedge:
            continue

        cleaned = FILLER_CLEANUP.sub("", original)
        cleaned = HEDGE_CLEANUP.sub("let's", cleaned)
        cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]

        if cleaned and cleaned.lower() != original.lower():
            reason = (
                "Removed hedging & hesitation fillers for decisive clarity"
                if (has_filler and has_hedge)
                else ("Removed hesitation fillers" if has_filler else "Replaced vague hedging with direct ownership")
            )
            rewrites.append(
                {
                    "timestamp": format_timestamp(float(seg.get("start", 0.0))),
                    "before": original,
                    "after": cleaned,
                    "why": reason,
                }
            )
        if len(rewrites) >= max_examples:
            break

    return rewrites


def generate_gemini_coaching_brief(
    transcript_text: str,
    overall_score: float,
    speech_metrics: Dict[str, Any],
    filler_stats: Dict[str, Any],
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Optional LLM narrative coaching via Gemini REST API when GEMINI_API_KEY is set."""
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key or not transcript_text.strip():
        return {"enabled": False, "coaching_brief": ""}

    import requests

    prompt = (
        "You are an executive communication coach. Based on the meeting transcript and "
        "objective metrics below, teach the speaker (1) what they communicated clearly, "
        "(2) 2 exact rewrites of weak moments, and (3) a 3-step drill for their next meeting.\n\n"
        f"Metrics: Score={overall_score}/100, WPM={speech_metrics.get('wpm')}, "
        f"Strict Fillers={filler_stats.get('strict_filler_count')}\n\n"
        f"Transcript:\n{transcript_text[:3500]}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    try:
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        return {"enabled": True, "model": model, "coaching_brief": text.strip()}
    except Exception as exc:
        return {"enabled": False, "reason": str(exc), "coaching_brief": ""}
