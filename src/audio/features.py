"""Acoustic and prosodic feature extraction from meeting audio."""

from __future__ import annotations

from typing import Any, Dict, List

import librosa
import numpy as np

from src.utils.helpers import safe_divide


def extract_audio_features(
    audio: np.ndarray,
    sr: int = 16000,
    top_db: float = 28.0,
    min_pause_s: float = 0.4,
    long_pause_s: float = 1.5,
) -> Dict[str, Any]:
    """Extract speech activity, pause distribution, volume dynamics, and pitch stats."""
    duration_s = safe_divide(len(audio), sr, 0.0)
    if len(audio) == 0 or duration_s < 0.2:
        return _empty_features(duration_s)

    rms = librosa.feature.rms(y=audio)[0]
    if float(np.max(rms)) < 1e-6:
        return _empty_features(duration_s)

    # Energy / volume in dB
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-7), ref=np.max)
    rms_db_mean = float(np.mean(rms_db))
    rms_db_std = float(np.std(rms_db))
    dynamic_range_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))

    # Speech vs silence intervals
    intervals = librosa.effects.split(audio, top_db=top_db)
    speech_samples = sum(int(end - start) for start, end in intervals)
    speech_duration_s = safe_divide(speech_samples, sr, 0.0)
    silence_duration_s = max(0.0, duration_s - speech_duration_s)
    speech_ratio = safe_divide(speech_duration_s, duration_s, 0.0)

    # Pause detection between speech intervals
    pauses: List[Dict[str, float]] = []
    for i in range(1, len(intervals)):
        gap_start = intervals[i - 1][1] / float(sr)
        gap_end = intervals[i][0] / float(sr)
        gap_dur = gap_end - gap_start
        if gap_dur >= min_pause_s:
            pauses.append(
                {
                    "start": round(gap_start, 2),
                    "end": round(gap_end, 2),
                    "duration": round(gap_dur, 2),
                }
            )

    long_pauses = [p for p in pauses if p["duration"] >= long_pause_s]
    avg_pause_s = (
        float(np.mean([p["duration"] for p in pauses])) if pauses else 0.0
    )

    # Pitch (F0) via YIN on speech range (65 Hz - 400 Hz)
    pitch_mean_hz = 0.0
    pitch_std_hz = 0.0
    pitch_range_hz = 0.0
    voiced_ratio = 0.0
    try:
        f0 = librosa.yin(audio, fmin=65.0, fmax=400.0, sr=sr)
        valid_f0 = f0[(f0 > 70.0) & (f0 < 390.0) & np.isfinite(f0)]
        voiced_ratio = safe_divide(len(valid_f0), len(f0), 0.0)
        if len(valid_f0) >= 5:
            pitch_mean_hz = float(np.mean(valid_f0))
            pitch_std_hz = float(np.std(valid_f0))
            pitch_range_hz = float(np.percentile(valid_f0, 90) - np.percentile(valid_f0, 10))
    except Exception:
        pass

    # Acoustic expressiveness score (0-100): rewards healthy pitch variation & volume dynamics
    pitch_component = min(50.0, (pitch_std_hz / 45.0) * 50.0)
    dynamics_component = min(50.0, (dynamic_range_db / 25.0) * 50.0)
    expressiveness_score = round(pitch_component + dynamics_component, 1)

    return {
        "duration_s": round(duration_s, 2),
        "speech_duration_s": round(speech_duration_s, 2),
        "silence_duration_s": round(silence_duration_s, 2),
        "speech_ratio": round(speech_ratio, 3),
        "pause_count": len(pauses),
        "long_pause_count": len(long_pauses),
        "avg_pause_s": round(avg_pause_s, 2),
        "pauses": pauses,
        "rms_db_mean": round(rms_db_mean, 2),
        "rms_db_std": round(rms_db_std, 2),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "pitch_mean_hz": round(pitch_mean_hz, 1),
        "pitch_std_hz": round(pitch_std_hz, 1),
        "pitch_range_hz": round(pitch_range_hz, 1),
        "voiced_ratio": round(voiced_ratio, 3),
        "expressiveness_score": expressiveness_score,
    }


def _empty_features(duration_s: float) -> Dict[str, Any]:
    return {
        "duration_s": round(duration_s, 2),
        "speech_duration_s": 0.0,
        "silence_duration_s": round(duration_s, 2),
        "speech_ratio": 0.0,
        "pause_count": 0,
        "long_pause_count": 0,
        "avg_pause_s": 0.0,
        "pauses": [],
        "rms_db_mean": -80.0,
        "rms_db_std": 0.0,
        "dynamic_range_db": 0.0,
        "pitch_mean_hz": 0.0,
        "pitch_std_hz": 0.0,
        "pitch_range_hz": 0.0,
        "voiced_ratio": 0.0,
        "expressiveness_score": 0.0,
    }
