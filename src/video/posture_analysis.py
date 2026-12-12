"""Optional offline posture, head orientation, and gaze-proxy analysis using MediaPipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from src.utils.config import get_logger
from src.utils.helpers import format_timestamp, safe_divide

logger = get_logger(__name__)

NON_JUDGMENTAL_DISCLAIMER = (
    "Approximate geometric observations from sampled video frames only. "
    "Head angle, eye direction, or posture does NOT prove confidence, honesty, attention, or engagement."
)

MODEL_DIR = Path("models") / "mediapipe"
MODEL_URLS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
}


def is_mediapipe_available() -> bool:
    """Return True if mediapipe can be imported."""
    try:
        import mediapipe  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def select_frames_for_pose(
    frame_items: Sequence[Dict[str, Any]], max_frames: int = 8
) -> List[Dict[str, Any]]:
    """Evenly subsample frames so MediaPipe does not run on every video frame."""
    items = [f for f in frame_items if Path(str(f.get("path", ""))).is_file()]
    if len(items) <= max_frames:
        return items
    indices = np.linspace(0, len(items) - 1, max_frames, dtype=int)
    return [items[int(i)] for i in indices]


def _ensure_task_models(model_dir: Path = MODEL_DIR) -> Optional[Dict[str, Path]]:
    """Ensure MediaPipe 1.x `.task` model files exist locally, downloading once if needed."""
    model_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for filename, url in MODEL_URLS.items():
        dest = model_dir / filename
        if not dest.is_file() or dest.stat().st_size == 0:
            try:
                import requests

                resp = requests.get(url, timeout=45)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            except Exception as exc:
                logger.warning("Could not download MediaPipe model %s: %s", filename, exc)
                return None
        paths[filename] = dest
    return paths


def _evaluate_landmarks(
    face_lms: Any,
    pose_lms: Any,
    ts: float,
) -> Dict[str, Any]:
    obs: Dict[str, Any] = {
        "timestamp_s": round(ts, 2),
        "timestamp": format_timestamp(ts),
        "face_detected": False,
        "approx_camera_facing": None,
        "head_orientation": "not_detected",
        "posture_note": "not_detected",
        "_yaw": None,
        "_tilt": None,
    }

    if face_lms:
        obs["face_detected"] = True
        nose_x = float(face_lms[1].x)
        left_x = float(face_lms[33].x)
        right_x = float(face_lms[263].x)
        eye_span = max(1e-4, abs(right_x - left_x))
        mid_x = (left_x + right_x) / 2.0
        yaw_proxy = (nose_x - mid_x) / eye_span
        obs["_yaw"] = abs(yaw_proxy)
        if abs(yaw_proxy) <= 0.18:
            obs["head_orientation"] = "centered_toward_camera"
            obs["approx_camera_facing"] = True
        elif yaw_proxy > 0.18:
            obs["head_orientation"] = "turned_slightly_right"
            obs["approx_camera_facing"] = False
        else:
            obs["head_orientation"] = "turned_slightly_left"
            obs["approx_camera_facing"] = False

    if pose_lms:
        l_sh = pose_lms[11]
        r_sh = pose_lms[12]
        l_vis = getattr(l_sh, "visibility", 1.0)
        r_vis = getattr(r_sh, "visibility", 1.0)
        if l_vis > 0.4 and r_vis > 0.4:
            tilt = abs(float(l_sh.y) - float(r_sh.y))
            obs["_tilt"] = tilt
            obs["posture_note"] = "shoulders_level" if tilt <= 0.05 else "shoulders_tilted"

    return obs


def analyze_posture_and_gaze(
    frame_items: Sequence[Dict[str, Any]],
    max_frames: int = 8,
    model_dir: Path = MODEL_DIR,
) -> Dict[str, Any]:
    """Run local MediaPipe FaceLandmarker & PoseLandmarker (1.x Tasks or legacy solutions)."""
    if not frame_items:
        return {
            "enabled": False,
            "status": "skipped",
            "reason": "No video frames available for posture/eye-contact analysis.",
            "disclaimer": NON_JUDGMENTAL_DISCLAIMER,
        }

    try:
        import mediapipe as mp  # type: ignore
    except Exception:
        return {
            "enabled": False,
            "status": "missing_dependency",
            "reason": (
                "MediaPipe is not installed. Install with `pip install mediapipe` "
                "to enable local head orientation, posture, and approximate eye-contact analysis."
            ),
            "disclaimer": NON_JUDGMENTAL_DISCLAIMER,
        }

    selected = select_frames_for_pose(frame_items, max_frames=max_frames)
    if not selected:
        return {
            "enabled": False,
            "status": "skipped",
            "reason": "No readable frame files found.",
            "disclaimer": NON_JUDGMENTAL_DISCLAIMER,
        }

    raw_observations: List[Dict[str, Any]] = []

    try:
        # Path 1: Legacy mp.solutions (mediapipe <= 0.10.x)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            mp_face = mp.solutions.face_mesh
            mp_pose = mp.solutions.pose
            with mp_face.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            ) as face_mesh, mp_pose.Pose(
                static_image_mode=True,
                model_complexity=0,
                min_detection_confidence=0.5,
            ) as pose:
                for item in selected:
                    img_rgb = np.asarray(Image.open(item["path"]).convert("RGB"))
                    ts = float(item.get("timestamp_s", 0.0))
                    f_res = face_mesh.process(img_rgb)
                    p_res = pose.process(img_rgb)
                    face_lms = f_res.multi_face_landmarks[0].landmark if f_res.multi_face_landmarks else None
                    pose_lms = p_res.pose_landmarks.landmark if p_res.pose_landmarks else None
                    raw_observations.append(_evaluate_landmarks(face_lms, pose_lms, ts))
        else:
            # Path 2: Modern MediaPipe Tasks API (mediapipe >= 0.10.20 / 1.4.0)
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore

            model_paths = _ensure_task_models(model_dir=model_dir)
            if not model_paths:
                return {
                    "enabled": False,
                    "status": "error",
                    "reason": "MediaPipe Tasks model files could not be loaded or downloaded.",
                    "disclaimer": NON_JUDGMENTAL_DISCLAIMER,
                }

            face_opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(model_paths["face_landmarker.task"])
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            pose_opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(model_paths["pose_landmarker_lite.task"])
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
            )
            with vision.FaceLandmarker.create_from_options(face_opts) as face_lm, \
                 vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm:
                for item in selected:
                    img_rgb = np.asarray(Image.open(item["path"]).convert("RGB"))
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                    ts = float(item.get("timestamp_s", 0.0))
                    f_res = face_lm.detect(mp_img)
                    p_res = pose_lm.detect(mp_img)
                    face_lms = f_res.face_landmarks[0] if f_res.face_landmarks else None
                    pose_lms = p_res.pose_landmarks[0] if p_res.pose_landmarks else None
                    raw_observations.append(_evaluate_landmarks(face_lms, pose_lms, ts))

        n = len(selected)
        face_detections = sum(1 for o in raw_observations if o["face_detected"])
        camera_facing = sum(1 for o in raw_observations if o["approx_camera_facing"] is True)
        pose_detections = sum(1 for o in raw_observations if o["posture_note"] != "not_detected")
        upright_posture = sum(1 for o in raw_observations if o["posture_note"] == "shoulders_level")
        yaw_offsets = [o["_yaw"] for o in raw_observations if o["_yaw"] is not None]
        shoulder_tilts = [o["_tilt"] for o in raw_observations if o["_tilt"] is not None]

        cleaned_obs = [
            {k: v for k, v in o.items() if not k.startswith("_")}
            for o in raw_observations
        ]

        face_rate = safe_divide(face_detections, n, 0.0)
        pose_rate = safe_divide(pose_detections, n, 0.0)
        approx_eye_contact_pct = (
            round(safe_divide(camera_facing * 100.0, face_detections, 0.0), 1)
            if face_detections > 0
            else 0.0
        )
        level_posture_pct = (
            round(safe_divide(upright_posture * 100.0, pose_detections, 0.0), 1)
            if pose_detections > 0
            else 0.0
        )
        confidence_score = round(min(1.0, 0.6 * face_rate + 0.4 * pose_rate), 2)
        confidence_explanation = (
            f"Face detected in {face_detections}/{n} sampled frames; "
            f"upper-body pose landmarks detected in {pose_detections}/{n} frames."
        )

        return {
            "enabled": True,
            "status": "ok",
            "frames_processed": n,
            "face_detection_rate": round(face_rate, 2),
            "pose_detection_rate": round(pose_rate, 2),
            "approx_camera_facing_pct": approx_eye_contact_pct,
            "approx_level_posture_pct": level_posture_pct,
            "mean_yaw_offset": round(float(np.mean(yaw_offsets)), 3) if yaw_offsets else None,
            "mean_shoulder_tilt": round(float(np.mean(shoulder_tilts)), 3) if shoulder_tilts else None,
            "confidence_score": confidence_score,
            "confidence_explanation": confidence_explanation,
            "frame_observations": cleaned_obs,
            "disclaimer": NON_JUDGMENTAL_DISCLAIMER,
        }
    except Exception as exc:
        logger.warning("MediaPipe analysis failed: %s", exc)
        return {
            "enabled": False,
            "status": "error",
            "reason": f"MediaPipe error: {exc}",
            "disclaimer": NON_JUDGMENTAL_DISCLAIMER,
        }
