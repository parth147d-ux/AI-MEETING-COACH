"""Audio extraction, FFmpeg probing, format normalization, and Whisper ASR."""

from __future__ import annotations

import gc
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf

from src.utils.config import get_logger
from src.utils.helpers import (
    FFMPEG_INSTALL_HELP,
    find_ffmpeg,
    find_ffprobe,
    get_device,
    is_audio_file,
    is_video_file,
    validate_media_file,
)

logger = get_logger(__name__)

NATIVE_SOUNDFILE_EXTS = {".wav", ".flac", ".ogg"}


class FFmpegMissingError(RuntimeError):
    """Raised when FFmpeg is required to decode a format but is not installed."""


class MediaDecodeError(RuntimeError):
    """Raised when a media container is corrupted, unreadable, or lacks an audio stream."""


def probe_media(input_path: Union[str, Path]) -> Dict[str, Any]:
    """Inspect media streams and codecs using ffprobe when available."""
    src = Path(input_path)
    ffprobe_exe = find_ffprobe()
    if not ffprobe_exe:
        return {
            "probed": False,
            "has_audio": True,
            "has_video": is_video_file(src),
            "duration_s": None,
            "audio_codec": None,
            "video_codec": None,
        }

    cmd = [
        ffprobe_exe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(src),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if proc.returncode != 0:
        raise MediaDecodeError(
            f"Cannot inspect '{src.name}' — file may be corrupted or use an unsupported container: "
            f"{proc.stderr.strip()}"
        )

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaDecodeError(f"Malformed ffprobe metadata for '{src.name}': {exc}") from exc

    streams = payload.get("streams", [])
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    fmt = payload.get("format", {})
    duration_s = float(fmt["duration"]) if fmt.get("duration") else None

    return {
        "probed": True,
        "has_audio": len(audio_streams) > 0,
        "has_video": len(video_streams) > 0,
        "duration_s": duration_s,
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
        "sample_rate": int(audio_streams[0]["sample_rate"]) if audio_streams and audio_streams[0].get("sample_rate") else None,
        "channels": int(audio_streams[0]["channels"]) if audio_streams and audio_streams[0].get("channels") else None,
        "video_codec": video_streams[0].get("codec_name") if video_streams else None,
    }


def is_whisper_ready_wav(path: Union[str, Path], target_sr: int = 16000) -> bool:
    """Return True if `path` is already a mono 16kHz PCM WAV (no conversion needed)."""
    src = Path(path)
    if src.suffix.lower() != ".wav":
        return False
    try:
        info = sf.info(str(src))
        return (
            info.samplerate == target_sr
            and info.channels == 1
            and info.format == "WAV"
            and info.subtype in {"PCM_16", "PCM_24", "PCM_32", "FLOAT"}
        )
    except Exception:
        return False


def extract_audio_to_wav(
    input_path: Union[str, Path],
    output_wav_path: Optional[Union[str, Path]] = None,
    sample_rate: int = 16000,
    max_mb: int = 500,
) -> Path:
    """Convert/extract meeting media into a 16kHz mono PCM WAV, skipping if already ready.

    Supports MP3, MP4, WAV, M4A, MKV, MOV, WEBM, FLAC, OGG via FFmpeg, with a
    zero-FFmpeg fallback for native WAV/FLAC/OGG via soundfile/librosa.
    """
    src = validate_media_file(input_path, max_mb=max_mb)

    # Avoid unnecessary conversion when the input is already Whisper-compatible
    if is_whisper_ready_wav(src, target_sr=sample_rate):
        logger.info("Skipping conversion; '%s' is already 16kHz mono WAV.", src.name)
        return src

    probe = probe_media(src)
    if probe.get("probed") and not probe.get("has_audio"):
        raise MediaDecodeError(
            f"Media file '{src.name}' contains no audio track to transcribe."
        )

    if output_wav_path is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="meeting_coach_"))
        dest = tmp_dir / f"{src.stem}_16k.wav"
    else:
        dest = Path(output_wav_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = find_ffmpeg()
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(src),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(dest),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
            err_tail = "\n".join(proc.stderr.strip().splitlines()[-6:])
            raise MediaDecodeError(
                f"FFmpeg failed while converting '{src.name}'. Possible corrupted file or missing codec.\n"
                f"Details: {err_tail}"
            )
        return dest

    # Native fallback without FFmpeg for uncompressed/open audio containers
    if is_audio_file(src) and src.suffix.lower() in NATIVE_SOUNDFILE_EXTS:
        try:
            audio, _ = librosa.load(str(src), sr=sample_rate, mono=True)
            if len(audio) == 0:
                raise MediaDecodeError(f"Audio file '{src.name}' decoded to 0 samples.")
            sf.write(str(dest), audio, sample_rate, subtype="PCM_16")
            return dest
        except MediaDecodeError:
            raise
        except Exception as exc:
            raise MediaDecodeError(
                f"Failed to decode '{src.name}' natively: {exc}"
            ) from exc

    # Optional torchvision fallback for video if PyAV backend happens to exist
    if is_video_file(src):
        try:
            import torchvision.io as tv_io

            _, audio_tensor, info = tv_io.read_video(str(src), pts_unit="sec")
            if audio_tensor.numel() > 0:
                audio_np = audio_tensor.mean(dim=0).numpy().astype(np.float32)
                orig_sr = int(info.get("audio_fps", sample_rate))
                if orig_sr != sample_rate:
                    audio_np = librosa.resample(audio_np, orig_sr=orig_sr, target_sr=sample_rate)
                sf.write(str(dest), audio_np, sample_rate, subtype="PCM_16")
                return dest
        except Exception:
            pass

    raise FFmpegMissingError(
        f"Cannot decode '{src.name}' ({src.suffix}) because FFmpeg was not found.\n{FFMPEG_INSTALL_HELP}"
    )


def load_audio(
    audio_path: Union[str, Path], sample_rate: int = 16000
) -> Tuple[np.ndarray, int]:
    """Load an audio file as a mono float32 numpy array."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        audio, sr = librosa.load(str(path), sr=sample_rate, mono=True)
    except Exception as exc:
        raise MediaDecodeError(f"Unable to load audio '{path.name}': {exc}") from exc
    return audio.astype(np.float32), int(sr)


def transcribe_audio(
    audio_input: Union[str, Path, np.ndarray],
    model_size: str = "base",
    device: Optional[str] = None,
    language: Optional[str] = None,
    unload_model: bool = True,
) -> Dict[str, Any]:
    """Transcribe audio with OpenAI Whisper, freeing VRAM after inference when requested."""
    import torch
    import whisper

    target_device = device or get_device()
    if isinstance(audio_input, np.ndarray):
        waveform = audio_input.astype(np.float32)
        duration = float(len(waveform) / 16000.0)
    else:
        waveform, sr = load_audio(audio_input, sample_rate=16000)
        duration = float(len(waveform) / float(sr))

    if len(waveform) == 0:
        return {
            "text": "",
            "language": language or "en",
            "segments": [],
            "duration": 0.0,
            "model_size": model_size,
            "device": target_device,
        }

    model = None
    try:
        try:
            model = whisper.load_model(model_size, device=target_device)
        except RuntimeError as exc:
            if target_device == "cuda" and "out of memory" in str(exc).lower():
                logger.warning("CUDA OOM loading Whisper '%s'; falling back to CPU.", model_size)
                torch.cuda.empty_cache()
                target_device = "cpu"
                model = whisper.load_model(model_size, device="cpu")
            else:
                raise

        fp16 = target_device == "cuda"
        options: Dict[str, Any] = {"fp16": fp16, "verbose": False}
        if language:
            options["language"] = language

        result = model.transcribe(waveform, **options)
    finally:
        if unload_model and model is not None:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    segments: List[Dict[str, Any]] = []
    for idx, seg in enumerate(result.get("segments", [])):
        segments.append(
            {
                "id": int(seg.get("id", idx)),
                "start": round(float(seg.get("start", 0.0)), 2),
                "end": round(float(seg.get("end", 0.0)), 2),
                "text": str(seg.get("text", "")).strip(),
            }
        )

    return {
        "text": str(result.get("text", "")).strip(),
        "language": str(result.get("language", language or "unknown")),
        "segments": segments,
        "duration": round(duration, 2),
        "model_size": model_size,
        "device": target_device,
    }
