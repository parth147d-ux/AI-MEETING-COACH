"""Speaker diarization with optional pyannote.audio and offline acoustic clustering.

Labels transcript segments consistently as `Speaker 1`, `Speaker 2`, etc.,
supports configurable min/max speaker bounds, fast-paths single-speaker input,
and flags potential overlapping-speech intervals without inventing real names.
"""

from __future__ import annotations

import gc
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils.config import get_hf_token, get_logger
from src.utils.helpers import format_timestamp, get_device, safe_divide

logger = get_logger(__name__)


def estimate_speaker_turns(
    audio: np.ndarray,
    sr: int,
    segments: List[Dict[str, Any]],
    min_speakers: int = 1,
    max_speakers: int = 4,
    prefer_pyannote: bool = True,
) -> Dict[str, Any]:
    """Diarize transcript segments into consistent speaker labels (`Speaker 1`, ...).

    Uses `pyannote.audio` when installed and `HF_TOKEN` is configured; otherwise
    runs offline acoustic MFCC + pitch + spectral clustering.
    """
    min_spk = max(1, int(min_speakers))
    max_spk = max(min_spk, int(max_speakers))

    if not segments:
        return {
            "speaker_count": 0,
            "method": "none",
            "segments": [],
            "speaker_stats": [],
            "overlaps": [],
        }

    # Fast-path for single-speaker configuration or very short audio
    if max_spk == 1 or len(audio) < sr * 0.5:
        labeled = _single_speaker_segments(segments)
        return {
            "speaker_count": 1,
            "method": "single-speaker-fastpath",
            "segments": labeled,
            "speaker_stats": _compute_speaker_stats(labeled),
            "overlaps": [],
        }

    if prefer_pyannote:
        pyannote_res = _try_pyannote_diarization(
            audio=audio,
            sr=sr,
            segments=segments,
            min_speakers=min_spk,
            max_speakers=max_spk,
        )
        if pyannote_res is not None:
            return pyannote_res

    return _acoustic_clustering_diarization(
        audio=audio,
        sr=sr,
        segments=segments,
        min_speakers=min_spk,
        max_speakers=max_spk,
    )


def _single_speaker_segments(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    labeled: List[Dict[str, Any]] = []
    for seg in segments:
        item = dict(seg)
        item["speaker"] = "Speaker 1"
        item["timestamp"] = format_timestamp(float(seg.get("start", 0.0)))
        labeled.append(item)
    return labeled


def _try_pyannote_diarization(
    audio: np.ndarray,
    sr: int,
    segments: List[Dict[str, Any]],
    min_speakers: int,
    max_speakers: int,
) -> Optional[Dict[str, Any]]:
    """Run pyannote.audio speaker diarization if installed and HF_TOKEN is set."""
    token = get_hf_token()
    if not token:
        return None

    try:
        import torch
        from pyannote.audio import Pipeline  # type: ignore
    except Exception:
        return None

    pipeline = None
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        device = get_device()
        if device == "cuda":
            pipeline.to(torch.device("cuda"))

        waveform = torch.from_numpy(audio).unsqueeze(0)
        diarization = pipeline(
            {"waveform": waveform, "sample_rate": sr},
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        turns: List[Dict[str, Any]] = []
        raw_map: Dict[str, str] = {}
        for turn, _, speaker_id in diarization.itertracks(yield_label=True):
            if speaker_id not in raw_map:
                raw_map[speaker_id] = f"Speaker {len(raw_map) + 1}"
            turns.append(
                {
                    "start": float(turn.start),
                    "end": float(turn.end),
                    "speaker": raw_map[speaker_id],
                }
            )

        overlaps = _find_turn_overlaps(turns)
        labeled = _align_segments_to_turns(segments, turns)
        return {
            "speaker_count": len(raw_map) or 1,
            "method": "pyannote.audio",
            "segments": labeled,
            "speaker_stats": _compute_speaker_stats(labeled),
            "overlaps": overlaps,
        }
    except Exception as exc:
        logger.warning("pyannote diarization failed (%s); falling back to acoustic clustering.", exc)
        return None
    finally:
        if pipeline is not None:
            del pipeline
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _align_segments_to_turns(
    segments: List[Dict[str, Any]], turns: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Assign each ASR segment to the speaker turn with maximum temporal overlap."""
    labeled: List[Dict[str, Any]] = []
    for seg in segments:
        s_start = float(seg.get("start", 0.0))
        s_end = max(s_start + 0.05, float(seg.get("end", s_start)))
        overlap_by_spk: Dict[str, float] = {}
        for turn in turns:
            ov = min(s_end, turn["end"]) - max(s_start, turn["start"])
            if ov > 0:
                spk = turn["speaker"]
                overlap_by_spk[spk] = overlap_by_spk.get(spk, 0.0) + ov

        best_spk = (
            max(overlap_by_spk.items(), key=lambda x: x[1])[0]
            if overlap_by_spk
            else "Speaker 1"
        )
        item = dict(seg)
        item["speaker"] = best_spk
        item["timestamp"] = format_timestamp(s_start)
        labeled.append(item)
    return labeled


def _find_turn_overlaps(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    overlaps: List[Dict[str, Any]] = []
    ordered = sorted(turns, key=lambda x: x["start"])
    for i in range(len(ordered) - 1):
        cur = ordered[i]
        nxt = ordered[i + 1]
        if nxt["start"] < cur["end"] and nxt["speaker"] != cur["speaker"]:
            ov_end = min(cur["end"], nxt["end"])
            if ov_end - nxt["start"] >= 0.25:
                overlaps.append(
                    {
                        "start": round(nxt["start"], 2),
                        "end": round(ov_end, 2),
                        "timestamp": format_timestamp(nxt["start"]),
                        "speakers": [cur["speaker"], nxt["speaker"]],
                    }
                )
    return overlaps


def _extract_chunk_embedding(chunk: np.ndarray, sr: int) -> Optional[np.ndarray]:
    if len(chunk) < int(0.35 * sr):
        return None
    mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
    centroid = librosa.feature.spectral_centroid(y=chunk, sr=sr)[0]
    rms = librosa.feature.rms(y=chunk)[0]

    pitch_med = 0.0
    try:
        f0 = librosa.yin(chunk, fmin=65.0, fmax=400.0, sr=sr)
        valid = f0[(f0 > 70.0) & (f0 < 390.0) & np.isfinite(f0)]
        if len(valid) >= 3:
            pitch_med = float(np.median(valid))
    except Exception:
        pass

    vec = np.concatenate(
        [
            np.mean(mfcc[1:], axis=1),
            np.std(mfcc[1:], axis=1),
            np.mean(delta[1:], axis=1),
            [
                float(np.mean(centroid)),
                float(np.std(centroid)),
                float(np.mean(rms)),
                pitch_med * 1.5,
            ],
        ]
    )
    return vec if np.all(np.isfinite(vec)) else None


def _acoustic_clustering_diarization(
    audio: np.ndarray,
    sr: int,
    segments: List[Dict[str, Any]],
    min_speakers: int,
    max_speakers: int,
) -> Dict[str, Any]:
    feature_rows: List[np.ndarray] = []
    valid_indices: List[int] = []

    for idx, seg in enumerate(segments):
        start_idx = max(0, int(float(seg.get("start", 0.0)) * sr))
        end_idx = min(len(audio), int(float(seg.get("end", 0.0)) * sr))
        emb = _extract_chunk_embedding(audio[start_idx:end_idx], sr)
        if emb is not None:
            feature_rows.append(emb)
            valid_indices.append(idx)

    if len(feature_rows) < 2 or len(feature_rows) < min_speakers:
        labeled = _single_speaker_segments(segments)
        return {
            "speaker_count": 1,
            "method": "acoustic-mfcc-clustering",
            "segments": labeled,
            "speaker_stats": _compute_speaker_stats(labeled),
            "overlaps": [],
        }

    X = StandardScaler().fit_transform(np.vstack(feature_rows))
    lower_k = max(2, min_speakers)
    upper_k = min(max_speakers, len(feature_rows) - 1)

    best_k = 1
    best_score = -1.0
    best_labels = np.zeros(len(feature_rows), dtype=int)

    if upper_k >= lower_k:
        for k in range(lower_k, upper_k + 1):
            labels = AgglomerativeClustering(n_clusters=k).fit_predict(X)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(X, labels))
            # If caller explicitly sets min_speakers >= 2, always pick best k >= min_speakers
            threshold = -1.0 if min_speakers >= 2 else 0.20
            if score > threshold and score > best_score:
                best_score = score
                best_k = k
                best_labels = labels

    label_map: Dict[int, str] = {}
    assigned_by_idx: Dict[int, str] = {}
    for seg_idx, raw_lbl in zip(valid_indices, best_labels):
        if int(raw_lbl) not in label_map:
            label_map[int(raw_lbl)] = f"Speaker {len(label_map) + 1}"
        assigned_by_idx[seg_idx] = label_map[int(raw_lbl)]

    labeled_segments: List[Dict[str, Any]] = []
    last_speaker = "Speaker 1"
    for idx, seg in enumerate(segments):
        spk = assigned_by_idx.get(idx, last_speaker)
        last_speaker = spk
        item = dict(seg)
        item["speaker"] = spk
        item["timestamp"] = format_timestamp(float(seg.get("start", 0.0)))
        labeled_segments.append(item)

    # Heuristic overlap/rapid-switch check on long segments when multiple speakers detected
    overlaps: List[Dict[str, Any]] = []
    if best_k > 1:
        for seg in labeled_segments:
            s_start = float(seg.get("start", 0.0))
            s_end = float(seg.get("end", s_start))
            if s_end - s_start >= 4.0:
                mid = (s_start + s_end) / 2.0
                e1 = _extract_chunk_embedding(audio[int(s_start * sr):int(mid * sr)], sr)
                e2 = _extract_chunk_embedding(audio[int(mid * sr):int(s_end * sr)], sr)
                if e1 is not None and e2 is not None:
                    # Large cosine distance inside one ASR block hints mid-segment speaker switch/overlap
                    n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
                    if n1 > 0 and n2 > 0:
                        cos_sim = float(np.dot(e1, e2) / (n1 * n2))
                        if cos_sim < 0.72:
                            overlaps.append(
                                {
                                    "start": round(mid, 2),
                                    "end": round(s_end, 2),
                                    "timestamp": format_timestamp(mid),
                                    "speakers": [seg["speaker"], "Other Speaker (mid-segment shift)"],
                                }
                            )

    return {
        "speaker_count": best_k,
        "silhouette_score": round(best_score, 3) if best_k > 1 else None,
        "method": "acoustic-mfcc-clustering",
        "segments": labeled_segments,
        "speaker_stats": _compute_speaker_stats(labeled_segments),
        "overlaps": overlaps,
    }


def _compute_speaker_stats(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    totals: Dict[str, Dict[str, float]] = {}
    total_dur = 0.0
    for seg in segments:
        spk = str(seg.get("speaker", "Speaker 1"))
        dur = max(0.1, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
        words = len(str(seg.get("text", "")).split())
        total_dur += dur
        if spk not in totals:
            totals[spk] = {"duration_s": 0.0, "words": 0.0, "turns": 0.0}
        totals[spk]["duration_s"] += dur
        totals[spk]["words"] += words
        totals[spk]["turns"] += 1

    stats: List[Dict[str, Any]] = []
    for spk, vals in totals.items():
        dur = vals["duration_s"]
        words = int(vals["words"])
        wpm = safe_divide(words, dur / 60.0, 0.0)
        share_pct = safe_divide(dur * 100.0, total_dur, 0.0)
        stats.append(
            {
                "speaker": spk,
                "turns": int(vals["turns"]),
                "duration_s": round(dur, 2),
                "talk_share_pct": round(share_pct, 1),
                "words": words,
                "wpm": round(wpm, 1),
            }
        )
    return sorted(stats, key=lambda x: x["duration_s"], reverse=True)
