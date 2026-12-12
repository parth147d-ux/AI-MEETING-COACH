"""Shared utility functions for AI Meeting Coach."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Union

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

FFMPEG_INSTALL_HELP = (
    "FFmpeg is not installed or not on PATH. Install it on Windows via:\n"
    "  winget install Gyan.FFmpeg\n"
    "or install the bundled Python binary via:\n"
    "  pip install imageio-ffmpeg\n"
    "Then restart your terminal/app (or set FFMPEG_BINARY in .env)."
)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory if it does not exist and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely, returning `default` when denominator is zero or near-zero."""
    if abs(denominator) < 1e-12:
        return default
    return float(numerator) / float(denominator)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_device(prefer_gpu: bool = True) -> str:
    """Return 'cuda' if PyTorch CUDA is available and preferred, otherwise 'cpu'."""
    if not prefer_gpu:
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def find_ffmpeg() -> Optional[str]:
    """Locate an ffmpeg executable and ensure its directory is on PATH."""
    env_override = os.environ.get("FFMPEG_BINARY", "").strip()
    if env_override and os.path.isfile(env_override):
        _prepend_to_path(os.path.dirname(env_override))
        return env_override

    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            _prepend_to_path(os.path.dirname(exe))
            return exe
    except Exception:
        pass

    candidate_patterns = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
        os.path.expandvars(r"%USERPROFILE%\scoop\apps\ffmpeg\current\bin\ffmpeg.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe"),
        os.path.expandvars(
            r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe"
        ),
    ]
    for pattern in candidate_patterns:
        for candidate in glob.glob(pattern):
            if os.path.isfile(candidate):
                _prepend_to_path(os.path.dirname(candidate))
                return candidate

    return None


def find_ffprobe() -> Optional[str]:
    """Locate ffprobe alongside ffmpeg or on system PATH."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    ffmpeg_exe = find_ffmpeg()
    if ffmpeg_exe:
        sibling = Path(ffmpeg_exe).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return str(sibling)
    return None


def get_ffmpeg_status() -> Dict[str, Any]:
    """Return structured FFmpeg detection and version info."""
    ffmpeg_exe = find_ffmpeg()
    ffprobe_exe = find_ffprobe()
    version = None
    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [ffmpeg_exe, "-version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout:
                version = proc.stdout.splitlines()[0].strip()
        except Exception:
            pass
    return {
        "installed": bool(ffmpeg_exe),
        "ffmpeg_path": ffmpeg_exe,
        "ffprobe_path": ffprobe_exe,
        "version": version,
        "install_help": FFMPEG_INSTALL_HELP,
    }


def _prepend_to_path(directory: str) -> None:
    current = os.environ.get("PATH", "")
    if directory and directory not in current.split(os.pathsep):
        os.environ["PATH"] = directory + os.pathsep + current


def is_video_file(path: Union[str, Path]) -> bool:
    """Return True if path has a supported video extension."""
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_audio_file(path: Union[str, Path]) -> bool:
    """Return True if path has a supported audio extension."""
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


def is_image_file(path: Union[str, Path]) -> bool:
    """Return True if path has a supported image extension."""
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def validate_media_file(path: Union[str, Path], max_mb: int = 500) -> Path:
    """Validate file existence, non-empty size, supported format, and size cap."""
    src = Path(path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Media file not found: {src}")
    size_bytes = src.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"Uploaded file '{src.name}' is empty (0 bytes).")
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_mb:
        raise ValueError(
            f"File '{src.name}' is {size_mb:.1f} MB, exceeding MAX_UPLOAD_MB={max_mb} MB."
        )
    if not (is_video_file(src) or is_audio_file(src)):
        raise ValueError(
            f"Unsupported media format '{src.suffix}'. Supported video: {sorted(VIDEO_EXTENSIONS)}, "
            f"audio: {sorted(AUDIO_EXTENSIONS)}."
        )
    return src


def save_uploaded_file(uploaded_file, target_dir: Union[str, Path], max_mb: int = 500) -> Path:
    """Persist a Streamlit UploadedFile (or file-like object with .name/.getbuffer) safely."""
    dest_dir = ensure_dir(target_dir)
    filename = Path(getattr(uploaded_file, "name", "recording.mp4")).name
    raw = uploaded_file.getbuffer() if hasattr(uploaded_file, "getbuffer") else uploaded_file.read()
    size_mb = len(raw) / (1024 * 1024)
    if len(raw) == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty (0 bytes).")
    if size_mb > max_mb:
        raise ValueError(f"Uploaded file '{filename}' ({size_mb:.1f} MB) exceeds {max_mb} MB limit.")
    dest_path = dest_dir / filename
    dest_path.write_bytes(raw)
    return dest_path
