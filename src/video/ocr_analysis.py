"""Offline slide & frame OCR using EasyOCR with frame deduplication and topic matching."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.config import get_logger
from src.utils.helpers import format_timestamp, get_device

logger = get_logger(__name__)


def is_easyocr_available() -> bool:
    """Return True if easyocr can be imported."""
    try:
        import easyocr  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def deduplicate_frame_paths(
    frame_items: Sequence[Dict[str, Any]],
    diff_threshold: float = 4.0,
    max_frames: int = 8,
) -> List[Dict[str, Any]]:
    """Select visually distinct frames so OCR does not run repeatedly on static slides."""
    selected: List[Dict[str, Any]] = []
    prev_gray: Optional[np.ndarray] = None

    for item in frame_items:
        p = Path(str(item["path"]))
        if not p.is_file():
            continue
        try:
            gray = np.asarray(
                Image.open(p).convert("L").resize((160, 90)),
                dtype=np.float32,
            )
        except Exception:
            continue

        if prev_gray is None or float(np.mean(np.abs(gray - prev_gray))) >= diff_threshold:
            selected.append({"timestamp_s": float(item.get("timestamp_s", 0.0)), "path": p})
            prev_gray = gray
        if len(selected) >= max_frames:
            break
    return selected


def match_text_to_topics(
    slide_text: str,
    topics: Sequence[str],
    chapters: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[str]:
    """Associate OCR slide text with the most relevant meeting topics or chapters."""
    candidates: List[str] = [t for t in topics if t]
    if chapters:
        for ch in chapters:
            title = str(ch.get("title", "")).strip()
            if title:
                candidates.append(title)
    if not slide_text.strip() or not candidates:
        return []

    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([slide_text] + candidates)
        sims = cosine_similarity(mat[0:1], mat[1:])[0]
        ranked = sorted(
            [(candidates[i], float(sims[i])) for i in range(len(candidates)) if sims[i] > 0.08],
            key=lambda x: x[1],
            reverse=True,
        )
        seen: List[str] = []
        for name, _ in ranked:
            if name not in seen:
                seen.append(name)
            if len(seen) >= 3:
                break
        return seen
    except ValueError:
        return []


def extract_slide_text(
    frame_items: Sequence[Union[str, Path, Dict[str, Any]]],
    topics: Optional[Sequence[str]] = None,
    chapters: Optional[Sequence[Dict[str, Any]]] = None,
    languages: Sequence[str] = ("en",),
    max_frames: int = 8,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run local EasyOCR on unique video frames or uploaded slide images."""
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(frame_items):
        if isinstance(item, dict):
            normalized.append(item)
        else:
            normalized.append({"timestamp_s": float(idx), "path": Path(item)})

    if not normalized:
        return {
            "enabled": False,
            "status": "skipped",
            "reason": "No slides or video frames supplied for OCR.",
            "slides": [],
        }

    try:
        import easyocr  # type: ignore
        import torch
    except Exception:
        return {
            "enabled": False,
            "status": "missing_dependency",
            "reason": (
                "EasyOCR is not installed. Install with `pip install easyocr` "
                "(without overwriting CUDA torch) to enable offline slide OCR."
            ),
            "slides": [],
        }

    selected = deduplicate_frame_paths(normalized, max_frames=max_frames)
    if not selected:
        return {
            "enabled": False,
            "status": "skipped",
            "reason": "No readable image frames available for OCR.",
            "slides": [],
        }

    use_gpu = prefer_gpu and get_device(prefer_gpu=True) == "cuda"
    reader = None
    slides: List[Dict[str, Any]] = []

    try:
        try:
            reader = easyocr.Reader(list(languages), gpu=use_gpu, verbose=False)
        except Exception as exc:
            if use_gpu:
                logger.warning("EasyOCR GPU init failed (%s); falling back to CPU.", exc)
                use_gpu = False
                reader = easyocr.Reader(list(languages), gpu=False, verbose=False)
            else:
                raise

        for item in selected:
            img_arr = np.asarray(Image.open(item["path"]).convert("RGB"))
            detections = reader.readtext(img_arr, detail=1)
            lines: List[str] = []
            confs: List[float] = []
            for det in detections:
                if len(det) >= 3 and float(det[2]) >= 0.35:
                    txt = str(det[1]).strip()
                    if txt:
                        lines.append(txt)
                        confs.append(float(det[2]))

            combined = " ".join(lines).strip()
            if combined:
                matched_topics = match_text_to_topics(
                    combined, topics=topics or [], chapters=chapters
                )
                ts = float(item.get("timestamp_s", 0.0))
                slides.append(
                    {
                        "timestamp_s": round(ts, 2),
                        "timestamp": format_timestamp(ts),
                        "path": str(item["path"]),
                        "text": combined,
                        "line_count": len(lines),
                        "confidence": round(float(np.mean(confs)), 3) if confs else 0.0,
                        "related_topics": matched_topics,
                    }
                )

        return {
            "enabled": True,
            "status": "ok",
            "device": "cuda" if use_gpu else "cpu",
            "frames_scanned": len(selected),
            "slides": slides,
            "reason": "",
        }
    except Exception as exc:
        logger.warning("EasyOCR failed: %s", exc)
        return {
            "enabled": False,
            "status": "error",
            "reason": f"EasyOCR error: {exc}",
            "slides": [],
        }
    finally:
        if reader is not None:
            del reader
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
