"""Filler word and discourse-marker detection with segment timestamps."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional

from src.utils.helpers import format_timestamp, safe_divide

STRICT_FILLERS = [
    "um",
    "uh",
    "umm",
    "uhh",
    "er",
    "erm",
    "ah",
    "you know",
    "i mean",
    "sort of",
    "kind of",
    "basically",
    "literally",
]

DISCOURSE_MARKERS = [
    "like",
    "actually",
    "honestly",
    "so",
    "right",
]


def _compile_patterns(phrases: List[str]) -> List[tuple[str, re.Pattern[str]]]:
    # Sort longest first so multi-word phrases are matched cleanly
    ordered = sorted(phrases, key=len, reverse=True)
    return [
        (p, re.compile(rf"\b{re.escape(p)}\b", flags=re.IGNORECASE))
        for p in ordered
    ]


_STRICT_PATTERNS = _compile_patterns(STRICT_FILLERS)
_DISCOURSE_PATTERNS = _compile_patterns(DISCOURSE_MARKERS)


def detect_fillers(
    transcript_text: str,
    segments: Optional[List[Dict[str, Any]]] = None,
    duration_s: float = 0.0,
    include_discourse_markers: bool = True,
) -> Dict[str, Any]:
    """Detect filler words and discourse markers across transcript and segments."""
    segments = segments or []
    words = re.findall(r"\b[\w']+\b", transcript_text)
    total_words = len(words)

    strict_counts: Counter[str] = Counter()
    discourse_counts: Counter[str] = Counter()
    occurrences: List[Dict[str, Any]] = []

    if segments:
        for seg in segments:
            seg_text = str(seg.get("text", ""))
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", start))

            for phrase, pattern in _STRICT_PATTERNS:
                matches = pattern.findall(seg_text)
                if matches:
                    strict_counts[phrase] += len(matches)
                    occurrences.append(
                        {
                            "phrase": phrase,
                            "category": "strict_filler",
                            "count": len(matches),
                            "start": round(start, 2),
                            "end": round(end, 2),
                            "timestamp": format_timestamp(start),
                            "context": seg_text.strip(),
                        }
                    )

            if include_discourse_markers:
                for phrase, pattern in _DISCOURSE_PATTERNS:
                    matches = pattern.findall(seg_text)
                    if matches:
                        discourse_counts[phrase] += len(matches)
    else:
        for phrase, pattern in _STRICT_PATTERNS:
            matches = pattern.findall(transcript_text)
            if matches:
                strict_counts[phrase] += len(matches)
        if include_discourse_markers:
            for phrase, pattern in _DISCOURSE_PATTERNS:
                matches = pattern.findall(transcript_text)
                if matches:
                    discourse_counts[phrase] += len(matches)

    strict_total = sum(strict_counts.values())
    discourse_total = sum(discourse_counts.values())
    combined_total = strict_total + discourse_total

    minutes = safe_divide(duration_s, 60.0, 0.0)
    strict_per_min = safe_divide(strict_total, minutes, 0.0) if minutes > 0 else 0.0
    total_per_min = safe_divide(combined_total, minutes, 0.0) if minutes > 0 else 0.0
    filler_ratio_pct = safe_divide(strict_total * 100.0, total_words, 0.0)

    return {
        "total_words": total_words,
        "strict_filler_count": strict_total,
        "discourse_marker_count": discourse_total,
        "total_filler_count": combined_total,
        "strict_fillers_per_min": round(strict_per_min, 2),
        "total_fillers_per_min": round(total_per_min, 2),
        "strict_filler_ratio_pct": round(filler_ratio_pct, 2),
        "strict_breakdown": dict(strict_counts.most_common()),
        "discourse_breakdown": dict(discourse_counts.most_common()),
        "occurrences": occurrences,
    }
