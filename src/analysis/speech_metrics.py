"""Speech pace, clarity, and segment-level delivery metrics."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.utils.helpers import format_timestamp, safe_divide


def compute_speech_metrics(
    transcript: Dict[str, Any],
    audio_features: Optional[Dict[str, Any]] = None,
    filler_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute speaking rate (WPM), articulation rate, lexical diversity, and pace timeline."""
    text = str(transcript.get("text", "")).strip()
    segments: List[Dict[str, Any]] = list(transcript.get("segments", []))
    audio_features = audio_features or {}
    filler_stats = filler_stats or {}

    duration_s = float(
        audio_features.get("duration_s")
        or transcript.get("duration")
        or (segments[-1]["end"] if segments else 0.0)
    )
    speech_duration_s = float(audio_features.get("speech_duration_s") or duration_s)

    tokens = re.findall(r"\b[\w']+\b", text.lower())
    word_count = len(tokens)
    unique_word_count = len(set(tokens))
    lexical_diversity = safe_divide(unique_word_count, word_count, 0.0)

    total_minutes = safe_divide(duration_s, 60.0, 0.0)
    speech_minutes = safe_divide(speech_duration_s, 60.0, 0.0)

    wpm = safe_divide(word_count, total_minutes, 0.0) if total_minutes > 0 else 0.0
    articulation_wpm = (
        safe_divide(word_count, speech_minutes, 0.0) if speech_minutes > 0 else wpm
    )

    if wpm == 0:
        pace_label = "no_speech"
    elif wpm < 105:
        pace_label = "too_slow"
    elif wpm <= 160:
        pace_label = "optimal"
    elif wpm <= 185:
        pace_label = "slightly_fast"
    else:
        pace_label = "too_fast"

    # Segment-by-segment WPM timeline
    segment_paces: List[Dict[str, Any]] = []
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        seg_dur = max(0.25, end - start)
        seg_words = len(re.findall(r"\b[\w']+\b", str(seg.get("text", ""))))
        seg_wpm = safe_divide(seg_words, seg_dur / 60.0, 0.0)
        segment_paces.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "timestamp": format_timestamp(start),
                "words": seg_words,
                "wpm": round(seg_wpm, 1),
                "text": str(seg.get("text", "")).strip(),
            }
        )

    question_count = text.count("?")

    # Clarity score (0-100): pace optimality (45) + low fillers (35) + pause balance (20)
    if wpm == 0:
        pace_score = 0.0
    elif 115 <= wpm <= 155:
        pace_score = 45.0
    else:
        deviation = min(abs(wpm - 135.0), 90.0)
        pace_score = max(10.0, 45.0 - (deviation / 90.0) * 35.0)

    strict_per_min = float(filler_stats.get("strict_fillers_per_min", 0.0))
    filler_score = max(0.0, 35.0 - strict_per_min * 4.5)

    speech_ratio = float(audio_features.get("speech_ratio", 0.75))
    if 0.55 <= speech_ratio <= 0.88:
        pause_score = 20.0
    else:
        pause_score = max(5.0, 20.0 - abs(speech_ratio - 0.72) * 35.0)

    clarity_score = round(pace_score + filler_score + pause_score, 1) if word_count > 0 else 0.0

    return {
        "duration_s": round(duration_s, 2),
        "speech_duration_s": round(speech_duration_s, 2),
        "word_count": word_count,
        "unique_word_count": unique_word_count,
        "lexical_diversity": round(lexical_diversity, 3),
        "wpm": round(wpm, 1),
        "articulation_wpm": round(articulation_wpm, 1),
        "pace_label": pace_label,
        "question_count": question_count,
        "clarity_score": clarity_score,
        "segment_paces": segment_paces,
    }
