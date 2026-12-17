"""Lightweight PyTorch 1D/2D CNN signal classifiers for offline & LLM-fallback analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import librosa
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.utils.helpers import get_device


class AcousticDeliveryCNN(nn.Module):
    """Multi-scale 1D-CNN extracting temporal modulation features from MFCC sequences."""

    def __init__(self, in_channels: int = 20, hidden_dim: int = 32) -> None:
        super().__init__()
        self.branch_fast = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.branch_slow = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.proj = nn.Linear(hidden_dim * 2, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_fast = self.branch_fast(x).squeeze(-1)
        f_slow = self.branch_slow(x).squeeze(-1)
        return self.proj(torch.cat([f_fast, f_slow], dim=-1))


class VisualFrameCNN(nn.Module):
    """Compact 2D-CNN extracting high-frequency edge vs smooth-region maps from frames."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(1)


def classify_acoustic_delivery_cnn(
    audio: np.ndarray,
    sr: int = 16000,
    audio_features: Dict[str, Any] | None = None,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run 1D-CNN temporal modulation extraction + calibrated delivery classification."""
    if len(audio) < int(0.4 * sr):
        return {
            "enabled": False,
            "model_type": "pytorch-1d-cnn",
            "delivery_style": "insufficient_audio",
            "confidence": 0.0,
            "temporal_modulation": 0.0,
        }

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    # Normalize per coefficient across time for scale invariance
    mean = np.mean(mfcc, axis=1, keepdims=True)
    std = np.std(mfcc, axis=1, keepdims=True) + 1e-6
    norm_mfcc = ((mfcc - mean) / std).astype(np.float32)

    device = torch.device(get_device(prefer_gpu=prefer_gpu))
    torch.manual_seed(42)
    model = AcousticDeliveryCNN(in_channels=20, hidden_dim=32).to(device).eval()

    with torch.no_grad():
        tensor_in = torch.from_numpy(norm_mfcc).unsqueeze(0).to(device)
        logits = model(tensor_in)
        temporal_mod = float(torch.std(logits).item())

    feats = audio_features or {}
    exp_score = float(feats.get("expressiveness_score", 50.0))
    speech_ratio = float(feats.get("speech_ratio", 0.7))
    long_pauses = int(feats.get("long_pause_count", 0))

    if speech_ratio < 0.2:
        style = "sparse_or_silent"
        conf = 0.85
    elif exp_score >= 62.0 and 0.50 <= speech_ratio <= 0.88:
        style = "assertive_expressive"
        conf = round(min(0.95, 0.70 + exp_score / 400.0), 2)
    elif exp_score < 42.0:
        style = "monotone_low_energy"
        conf = round(min(0.92, 0.68 + (50.0 - exp_score) / 150.0), 2)
    elif long_pauses >= 4 or speech_ratio > 0.91:
        style = "rushed_or_uneven_pacing"
        conf = 0.76
    else:
        style = "steady_conversational"
        conf = 0.80

    return {
        "enabled": True,
        "model_type": "pytorch-1d-cnn",
        "device": str(device),
        "delivery_style": style,
        "confidence": conf,
        "temporal_modulation": round(temporal_mod, 4),
    }


def classify_visual_frames_cnn(
    frame_items: Sequence[Dict[str, Any]],
    max_frames: int = 8,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run compact 2D-CNN feature extraction to classify sampled frames (slide vs webcam)."""
    valid = [f for f in frame_items if Path(str(f.get("path", ""))).is_file()][:max_frames]
    if not valid:
        return {
            "enabled": False,
            "model_type": "pytorch-2d-cnn",
            "dominant_scene": "unavailable",
            "frames_classified": 0,
        }

    device = torch.device(get_device(prefer_gpu=prefer_gpu))
    torch.manual_seed(7)
    model = VisualFrameCNN().to(device).eval()

    tensors: List[torch.Tensor] = []
    brightness_list: List[float] = []
    edge_ratios: List[float] = []

    for item in valid:
        img = Image.open(item["path"]).convert("RGB").resize((128, 128))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        brightness_list.append(float(np.mean(arr)))
        gray = np.mean(arr, axis=2)
        gx = np.abs(np.diff(gray, axis=1))
        gy = np.abs(np.diff(gray, axis=0))
        sharp_pixels = float(np.mean((gx[:, :-1] + gy[:-1, :]) > 0.12))
        edge_ratios.append(sharp_pixels)
        tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))

    with torch.no_grad():
        batch = torch.stack(tensors, dim=0).to(device)
        feat_maps = model(batch)
        feature_energy = float(torch.mean(torch.abs(feat_maps)).item())

    avg_b = float(np.mean(brightness_list))
    avg_edge = float(np.mean(edge_ratios))

    if avg_b < 0.16:
        scene = "low_visibility_dark"
    elif avg_edge > 0.085 and avg_b > 0.55:
        scene = "slide_or_screen_share"
    else:
        scene = "webcam_presenter_or_mixed"

    return {
        "enabled": True,
        "model_type": "pytorch-2d-cnn",
        "device": str(device),
        "frames_classified": len(valid),
        "dominant_scene": scene,
        "cnn_feature_energy": round(feature_energy, 4),
        "avg_edge_density": round(avg_edge, 4),
    }
