"""Subtitle (SRT) and formatted plain-text transcript exporters."""

from __future__ import annotations

from typing import Any, Dict, List

from src.utils.helpers import format_timestamp


def _format_srt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SubRip (.srt) subtitles."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def export_segments_to_srt(segments: List[Dict[str, Any]]) -> str:
    """Export speaker-labeled transcript segments to valid SubRip (.srt) format."""
    blocks: List[str] = []
    idx = 1
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        end = max(start + 0.5, float(seg.get("end", start + 1.0)))
        speaker = str(seg.get("speaker", "Speaker 1")).strip()
        blocks.append(
            f"{idx}\n"
            f"{_format_srt_time(start)} --> {_format_srt_time(end)}\n"
            f"[{speaker}] {text}"
        )
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def _format_vtt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm for WebVTT (.vtt) captions."""
    return _format_srt_time(seconds).replace(",", ".")


def export_segments_to_vtt(segments: List[Dict[str, Any]]) -> str:
    """Export speaker-labeled transcript segments to valid WebVTT (.vtt) format."""
    blocks: List[str] = ["WEBVTT"]
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        end = max(start + 0.5, float(seg.get("end", start + 1.0)))
        speaker = str(seg.get("speaker", "Speaker 1")).strip()
        blocks.append(
            f"{_format_vtt_time(start)} --> {_format_vtt_time(end)}\n"
            f"<v {speaker}>{text}"
        )
    return "\n\n".join(blocks) + "\n" if len(blocks) > 1 else ""


def export_segments_to_txt(segments: List[Dict[str, Any]]) -> str:
    """Export speaker-labeled transcript segments to clean timestamped plain text."""
    lines: List[str] = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        ts = format_timestamp(float(seg.get("start", 0.0)))
        speaker = str(seg.get("speaker", "Speaker 1")).strip()
        lines.append(f"[{ts}] {speaker}: {text}")
    return "\n".join(lines) + ("\n" if lines else "")
