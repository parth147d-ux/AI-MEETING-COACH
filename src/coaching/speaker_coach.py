"""Per-speaker communication evaluation and coaching reports."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np

from src.analysis.filler_detection import detect_fillers
from src.audio.features import extract_audio_features
from src.utils.helpers import safe_divide

ACKNOWLEDGEMENT_CUES = re.compile(
    r"\b(good point|i agree|makes sense|building on|to your point|thanks for|got it|understood|right, so)\b",
    flags=re.IGNORECASE,
)


def evaluate_speakers(
    segments: List[Dict[str, Any]],
    audio: Optional[np.ndarray] = None,
    sr: int = 16000,
) -> List[Dict[str, Any]]:
    """Build individual performance reports for every detected speaker (`Speaker 1`, ...).

    Strictly separates observed transcript/acoustic metrics from coaching
    interpretations and never invents real-world participant names.
    """
    if not segments:
        return []

    by_speaker: Dict[str, List[Dict[str, Any]]] = {}
    total_duration = 0.0
    responsive_turns: Dict[str, int] = {}

    prev_speaker: Optional[str] = None
    for seg in segments:
        spk = str(seg.get("speaker", "Speaker 1"))
        dur = max(0.1, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
        total_duration += dur
        by_speaker.setdefault(spk, []).append(seg)

        txt = str(seg.get("text", ""))
        if prev_speaker is not None and prev_speaker != spk and ACKNOWLEDGEMENT_CUES.search(txt):
            responsive_turns[spk] = responsive_turns.get(spk, 0) + 1
        prev_speaker = spk

    reports: List[Dict[str, Any]] = []
    for spk, spk_segs in by_speaker.items():
        spk_dur = sum(
            max(0.1, float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
            for s in spk_segs
        )
        spk_text = " ".join(str(s.get("text", "")).strip() for s in spk_segs).strip()
        words = len(re.findall(r"\b[\w']+\b", spk_text))
        wpm = safe_divide(words, spk_dur / 60.0, 0.0)
        talk_share = safe_divide(spk_dur * 100.0, total_duration, 0.0)

        filler_stats = detect_fillers(spk_text, segments=spk_segs, duration_s=spk_dur)
        fillers_per_min = float(filler_stats["strict_fillers_per_min"])

        questions_asked = spk_text.count("?")
        ack_count = responsive_turns.get(spk, 0)
        avg_words_per_turn = safe_divide(words, len(spk_segs), 0.0)

        # Acoustic confidence/expressiveness proxy when audio waveform is provided
        expressiveness = None
        if audio is not None and len(audio) > int(0.5 * sr):
            chunks = []
            for s in spk_segs:
                i0 = max(0, int(float(s.get("start", 0.0)) * sr))
                i1 = min(len(audio), int(float(s.get("end", 0.0)) * sr))
                if i1 > i0:
                    chunks.append(audio[i0:i1])
            if chunks:
                spk_audio = np.concatenate(chunks)
                feats = extract_audio_features(spk_audio, sr=sr)
                expressiveness = float(feats.get("expressiveness_score", 0.0))

        # Clarity & conciseness sub-score (0-100)
        pace_score = 45.0 if 110 <= wpm <= 160 else max(15.0, 45.0 - abs(wpm - 135.0) * 0.4)
        filler_score = max(0.0, 35.0 - fillers_per_min * 4.5)
        concise_score = 20.0 if avg_words_per_turn <= 55 else max(8.0, 20.0 - (avg_words_per_turn - 55) * 0.15)
        clarity_score = round(min(100.0, pace_score + filler_score + concise_score), 1) if words > 0 else 0.0

        strengths: List[str] = []
        improvements: List[str] = []

        if 110 <= wpm <= 160:
            strengths.append(f"Steady speaking pace ({round(wpm, 1)} WPM).")
        elif wpm > 160:
            improvements.append(f"Slow down slightly from {round(wpm, 1)} WPM toward 120–155 WPM.")
        elif words > 10:
            improvements.append(f"Increase baseline pace slightly from {round(wpm, 1)} WPM.")

        if fillers_per_min <= 1.5:
            strengths.append(f"Clean delivery with low strict fillers ({filler_stats['strict_filler_count']} total).")
        else:
            improvements.append(
                f"Reduce filler words ({filler_stats['strict_filler_count']} strict fillers, {fillers_per_min}/min) by pausing silently."
            )

        if questions_asked >= 1 or ack_count >= 1:
            strengths.append(
                f"Interactive engagement observed ({questions_asked} question(s), {ack_count} explicit acknowledgement turn(s))."
            )
        elif words > 60:
            improvements.append("Ask at least 1–2 check-in questions to invite alignment.")

        if len(by_speaker) > 1 and talk_share > 65.0:
            improvements.append(
                f"High talk share ({round(talk_share, 1)}%); leave room for other speakers to weigh in."
            )
        elif len(by_speaker) > 1 and talk_share < 15.0:
            improvements.append(
                f"Low talk share ({round(talk_share, 1)}%); speak up earlier with concise points."
            )

        reports.append(
            {
                "speaker": spk,
                "turns": len(spk_segs),
                "duration_s": round(spk_dur, 2),
                "talk_share_pct": round(talk_share, 1),
                "word_count": words,
                "avg_words_per_turn": round(avg_words_per_turn, 1),
                "wpm": round(wpm, 1),
                "strict_filler_count": filler_stats["strict_filler_count"],
                "strict_fillers_per_min": fillers_per_min,
                "top_fillers": filler_stats["strict_breakdown"],
                "clarity_score": clarity_score,
                "acoustic_expressiveness": expressiveness,
                "questions_asked": questions_asked,
                "listening_acknowledgements": ack_count,
                "observed_strengths": strengths,
                "coaching_recommendations": improvements,
                "disclaimer": (
                    "Metrics reflect observed transcript and acoustic patterns; "
                    "listening/confidence scores are approximate behavioral indicators, not psychological diagnoses."
                ),
            }
        )

    return sorted(reports, key=lambda x: x["duration_s"], reverse=True)
