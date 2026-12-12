"""Visual analysis ('see') module for meeting video recordings.

Extracts sampled keyframes via ffmpeg (or torchvision fallback), computes
lighting, sharpness, motion/scene-change, and slide-change metrics, and
optionally runs Gemini Vision coaching if GEMINI_API_KEY is configured.
"""

from __future__ import annotations

import base64
import io
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from src.utils.config import get_gemini_api_key
from src.utils.helpers import find_ffmpeg, format_timestamp, safe_divide


def sample_video_frames(
    video_path: Union[str, Path],
    sample_interval_s: float = 5.0,
    max_frames: int = 24,
    output_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Sample frames from a video file at `sample_interval_s` intervals.

    Returns a list of dicts: `{"timestamp_s": float, "path": Path, "image": PIL.Image}`.
    """
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")

    dest_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="mc_frames_"))
    dest_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = find_ffmpeg()
    frames: List[Dict[str, Any]] = []

    if ffmpeg_exe:
        fps_expr = f"fps=1/{max(0.5, sample_interval_s)}"
        pattern = str(dest_dir / "frame_%04d.jpg")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(src),
            "-vf",
            f"{fps_expr},scale='min(960,iw)':-2",
            "-frames:v",
            str(max_frames),
            "-q:v",
            "3",
            pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            for idx, img_path in enumerate(sorted(dest_dir.glob("frame_*.jpg"))):
                img = Image.open(img_path).convert("RGB")
                frames.append(
                    {
                        "timestamp_s": round(idx * sample_interval_s, 2),
                        "path": img_path,
                        "image": img,
                    }
                )
            return frames

    # Fallback via torchvision.io.read_video
    try:
        import torchvision.io as tv_io

        video_tensor, _, info = tv_io.read_video(str(src), pts_unit="sec")
        fps = float(info.get("video_fps", 25.0)) or 25.0
        total_frames = int(video_tensor.shape[0])
        if total_frames > 0:
            step = max(1, int(round(fps * sample_interval_s)))
            indices = list(range(0, total_frames, step))[:max_frames]
            for idx, frame_idx in enumerate(indices):
                arr = video_tensor[frame_idx].numpy()
                img = Image.fromarray(arr).convert("RGB")
                img.thumbnail((640, 640))
                img_path = dest_dir / f"frame_{idx + 1:04d}.jpg"
                img.save(img_path, format="JPEG", quality=85)
                frames.append(
                    {
                        "timestamp_s": round(frame_idx / fps, 2),
                        "path": img_path,
                        "image": img,
                    }
                )
            return frames
    except Exception:
        pass

    return frames


def analyze_frames(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute lighting, sharpness, visual motion, and scene/slide transitions."""
    if not frames:
        return {
            "available": False,
            "frames_analyzed": 0,
            "avg_brightness": 0.0,
            "lighting_status": "unavailable",
            "avg_sharpness": 0.0,
            "avg_visual_change": 0.0,
            "scene_changes": [],
            "keyframe_paths": [],
            "visual_engagement_score": 0.0,
            "notes": [
                "No video frames could be extracted (audio-only input or ffmpeg unavailable)."
            ],
        }

    brightness_vals: List[float] = []
    sharpness_vals: List[float] = []
    change_vals: List[float] = []
    scene_changes: List[Dict[str, Any]] = []
    keyframe_paths: List[str] = []

    prev_gray: Optional[np.ndarray] = None

    for idx, item in enumerate(frames):
        img: Image.Image = item["image"]
        ts = float(item["timestamp_s"])
        gray = np.asarray(img.convert("L"), dtype=np.float32)

        brightness = float(np.mean(gray))
        brightness_vals.append(brightness)

        # Gradient-based sharpness proxy
        gx = np.diff(gray, axis=1)
        gy = np.diff(gray, axis=0)
        sharpness = float((np.mean(np.abs(gx)) + np.mean(np.abs(gy))) / 2.0)
        sharpness_vals.append(sharpness)

        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = float(np.mean(np.abs(gray - prev_gray)))
            change_vals.append(diff)
            if diff >= 18.0:
                scene_changes.append(
                    {
                        "timestamp_s": ts,
                        "timestamp": format_timestamp(ts),
                        "change_magnitude": round(diff, 2),
                        "path": str(item["path"]),
                    }
                )
        prev_gray = gray

        if idx == 0 or idx == len(frames) - 1 or (
            scene_changes and scene_changes[-1]["timestamp_s"] == ts
        ):
            keyframe_paths.append(str(item["path"]))

    avg_brightness = float(np.mean(brightness_vals))
    avg_sharpness = float(np.mean(sharpness_vals))
    avg_change = float(np.mean(change_vals)) if change_vals else 0.0

    if avg_brightness < 55:
        lighting_status = "too_dark"
    elif avg_brightness > 215:
        lighting_status = "overexposed"
    else:
        lighting_status = "good"

    # Visual engagement score (0-100) from lighting + sharpness + visual dynamism
    light_score = 35.0 if lighting_status == "good" else 15.0
    sharp_score = min(35.0, (avg_sharpness / 12.0) * 35.0)
    motion_score = min(30.0, (avg_change / 15.0) * 30.0) if change_vals else 15.0
    visual_engagement_score = round(light_score + sharp_score + motion_score, 1)

    notes: List[str] = []
    if lighting_status == "too_dark":
        notes.append("Video frames appear under-lit (dark). Improve front lighting.")
    elif lighting_status == "overexposed":
        notes.append("Video frames appear overexposed/washed out. Reduce backlight.")
    if avg_sharpness < 4.0:
        notes.append("Frames appear blurry or low-detail; check camera focus or resolution.")
    if len(frames) >= 4 and avg_change < 1.5:
        notes.append("Visuals are nearly static across the recording (frozen or minimal movement/slide updates).")

    return {
        "available": True,
        "frames_analyzed": len(frames),
        "avg_brightness": round(avg_brightness, 1),
        "lighting_status": lighting_status,
        "avg_sharpness": round(avg_sharpness, 2),
        "avg_visual_change": round(avg_change, 2),
        "scene_changes": scene_changes,
        "keyframe_paths": keyframe_paths[:8],
        "visual_engagement_score": visual_engagement_score,
        "notes": notes,
    }


def analyze_video_file(
    video_path: Union[str, Path],
    sample_interval_s: float = 5.0,
    max_frames: int = 24,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Sample and analyze frames from a video file."""
    frames = sample_video_frames(
        video_path,
        sample_interval_s=sample_interval_s,
        max_frames=max_frames,
        output_dir=output_dir,
    )
    result = analyze_frames(frames)
    result["frames"] = [
        {"timestamp_s": f["timestamp_s"], "path": str(f["path"])} for f in frames
    ]
    return result


def analyze_keyframes_with_gemini(
    keyframe_paths: List[str],
    transcript_excerpt: str = "",
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Optional multimodal VLM visual coaching using Gemini REST API.

    Reads GEMINI_API_KEY strictly from environment/.env (never frontend).
    Never fabricates visual observations when disabled.
    """
    key = (api_key or get_gemini_api_key()).strip()
    if not key or not keyframe_paths:
        return {
            "enabled": False,
            "reason": "No GEMINI_API_KEY provided or no keyframes available.",
            "visual_coaching": "",
        }

    import requests

    parts: List[Dict[str, Any]] = [
        {
            "text": (
                "You are an expert presentation & meeting coach. Look at these sampled "
                "meeting video frames and the transcript excerpt. Give concise, honest "
                "visual coaching on: (1) camera framing & body language / eye contact, "
                "(2) slide/screen-share clarity (if any slides are visible), and "
                "(3) 3 specific visual improvements to apply in the next meeting.\n\n"
                f"Transcript excerpt:\n{transcript_excerpt[:1500]}"
            )
        }
    ]

    for path_str in keyframe_paths[:6]:
        p = Path(path_str)
        if not p.exists():
            continue
        img = Image.open(p).convert("RGB")
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    try:
        resp = requests.post(
            url,
            json={"contents": [{"parts": parts}]},
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        return {
            "enabled": True,
            "model": model,
            "visual_coaching": text.strip(),
        }
    except Exception as exc:
        return {
            "enabled": False,
            "reason": f"Gemini Vision request failed: {exc}",
            "visual_coaching": "",
        }


def analyze_keyframes_with_ollama(
    keyframe_paths: List[str],
    transcript_excerpt: str = "",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Local offline multimodal VLM visual coaching using an Ollama vision model (e.g. gemma3:4b)."""
    import requests
    from src.llm.provider import OllamaProvider

    provider = OllamaProvider(base_url=base_url)
    vision_model = model or provider.find_vision_model()
    if not vision_model or not keyframe_paths:
        return {
            "enabled": False,
            "reason": "No local Ollama vision model (e.g. gemma3:4b) or keyframes available.",
            "visual_coaching": "",
        }

    images_b64: List[str] = []
    for path_str in keyframe_paths[:4]:
        p = Path(path_str)
        if not p.exists():
            continue
        img = Image.open(p).convert("RGB")
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        images_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))

    if not images_b64:
        return {"enabled": False, "reason": "No readable keyframes.", "visual_coaching": ""}

    prompt = (
        "You are an objective presentation & meeting coach. Look at these sampled meeting keyframes "
        "and transcript excerpt. State only what is visibly observable: (1) camera framing & lighting, "
        "(2) slide/screen readability if slides appear, and (3) 3 concrete visual improvements. "
        "Do not guess hidden mental states.\n\n"
        f"Transcript excerpt:\n{transcript_excerpt[:1200]}"
    )

    try:
        resp = requests.post(
            f"{provider.base_url}/api/chat",
            json={
                "model": vision_model,
                "stream": False,
                "keep_alive": "20s",
                "options": {"temperature": 0.2, "num_predict": 500},
                "messages": [{"role": "user", "content": prompt, "images": images_b64}],
            },
            timeout=90,
        )
        resp.raise_for_status()
        text = str(resp.json().get("message", {}).get("content", "")).strip()
        return {
            "enabled": bool(text),
            "provider": "ollama-vision",
            "model": vision_model,
            "visual_coaching": text,
        }
    except Exception as exc:
        return {
            "enabled": False,
            "reason": f"Local Ollama Vision failed: {exc}",
            "visual_coaching": "",
        }
