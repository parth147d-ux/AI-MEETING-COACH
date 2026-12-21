"""Turn-taking balance and collaborative vs. directive tone heuristics."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from src.utils.helpers import safe_divide

COLLABORATIVE_CUES = re.compile(
    r"\b(we|our|us|let's|together|agree|good point|makes sense|thank you|thanks|"
    r"what do you think|thoughts|feedback|appreciate)\b",
    flags=re.IGNORECASE,
)

DIRECTIVE_CUES = re.compile(
    r"\b(must|have to|need to|required|mandatory|deadline|immediately|asap|"
    r"you should|you need)\b",
    flags=re.IGNORECASE,
)


def analyze_balance_and_tone(
    segments: List[Dict[str, Any]],
    speaker_reports: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute speaking-time balance score and collaborative vs. directive tone counts."""
    full_text = " ".join(str(s.get("text", "")) for s in segments)
    collab_count = len(COLLABORATIVE_CUES.findall(full_text))
    directive_count = len(DIRECTIVE_CUES.findall(full_text))
    total_cues = collab_count + directive_count

    collab_ratio = round(safe_divide(collab_count, total_cues, 0.5), 2) if total_cues > 0 else 0.5
    if total_cues == 0:
        tone_label = "neutral_informational"
    elif collab_ratio >= 0.65:
        tone_label = "collaborative"
    elif collab_ratio <= 0.35:
        tone_label = "directive"
    else:
        tone_label = "balanced"

    # Speaking-time balance across speakers (100 = perfectly even distribution)
    shares = [float(r.get("talk_share_pct", 0.0)) for r in speaker_reports if float(r.get("talk_share_pct", 0.0)) > 0]
    n_spk = len(shares)
    if n_spk <= 1:
        balance_score = 100.0
        balance_note = "Single-speaker recording."
        dominant_speaker = speaker_reports[0]["speaker"] if speaker_reports else None
    else:
        ideal = 100.0 / n_spk
        total_dev = sum(abs(s - ideal) for s in shares)
        max_dev = 2.0 * (100.0 - ideal)
        balance_score = round(max(0.0, 100.0 * (1.0 - safe_divide(total_dev, max_dev, 0.0))), 1)
        top = max(speaker_reports, key=lambda r: float(r.get("talk_share_pct", 0.0)))
        dominant_speaker = top["speaker"]
        if float(top.get("talk_share_pct", 0.0)) >= 65.0:
            balance_note = f"{top['speaker']} held {top['talk_share_pct']}% of talk time; invite quieter speakers earlier."
        elif balance_score >= 75.0:
            balance_note = "Well-balanced participation across speakers."
        else:
            balance_note = "Moderately uneven talk distribution across speakers."

    return {
        "speaker_count": n_spk,
        "balance_score": balance_score,
        "balance_note": balance_note,
        "dominant_speaker": dominant_speaker,
        "collaborative_cue_count": collab_count,
        "directive_cue_count": directive_count,
        "collaborative_ratio": collab_ratio,
        "tone_label": tone_label,
    }
