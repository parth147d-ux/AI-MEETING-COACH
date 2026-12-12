"""Stage 4 tests: real EasyOCR slide extraction, topic matching, and MediaPipe 1.4.0 tasks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw, ImageFont

from src.video.ocr_analysis import (
    deduplicate_frame_paths,
    extract_slide_text,
    is_easyocr_available,
    match_text_to_topics,
)
from src.video.posture_analysis import (
    NON_JUDGMENTAL_DISCLAIMER,
    analyze_posture_and_gaze,
    is_mediapipe_available,
    select_frames_for_pose,
)


class TestStage4OCRAndMediaPipe(unittest.TestCase):
    def test_frame_deduplication_and_topic_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "s1.png"
            p2 = Path(tmp) / "s2_dup.png"
            p3 = Path(tmp) / "s3_diff.png"

            img1 = Image.new("RGB", (200, 120), color=(240, 240, 240))
            ImageDraw.Draw(img1).text((10, 20), "Q3 API Roadmap", fill=(10, 10, 10))
            img1.save(p1)
            img1.save(p2)

            img3 = Image.new("RGB", (200, 120), color=(25, 25, 25))
            img3.save(p3)

            selected = deduplicate_frame_paths(
                [
                    {"timestamp_s": 0.0, "path": p1},
                    {"timestamp_s": 5.0, "path": p2},
                    {"timestamp_s": 10.0, "path": p3},
                ]
            )
            self.assertEqual(len(selected), 2)

            topics = match_text_to_topics(
                "Q3 API roadmap latency benchmarks and SQL indexing",
                topics=["frontend css", "api roadmap", "sql indexing"],
            )
            self.assertIn("api roadmap", topics)

    def test_real_easyocr_reads_rendered_slide(self) -> None:
        self.assertTrue(is_easyocr_available())
        with tempfile.TemporaryDirectory() as tmp:
            slide_img = Path(tmp) / "slide.png"
            img = Image.new("RGB", (720, 240), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype("arial.ttf", 44)
            except Exception:
                font = ImageFont.load_default()
            draw.text((40, 80), "API LATENCY 120MS", fill=(10, 10, 10), font=font)
            img.save(slide_img)

            res = extract_slide_text(
                [{"timestamp_s": 10.0, "path": slide_img}],
                topics=["api latency", "hiring plan"],
            )
            self.assertTrue(res["enabled"], msg=res.get("reason"))
            self.assertEqual(len(res["slides"]), 1)
            extracted = res["slides"][0]["text"].lower()
            self.assertTrue("api" in extracted or "latency" in extracted, msg=extracted)

    def test_real_mediapipe_tasks_execution_and_subsampling(self) -> None:
        self.assertTrue(is_mediapipe_available())
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for i in range(6):
                p = Path(tmp) / f"f{i}.jpg"
                Image.new("RGB", (160, 160), color=(120, 120, 120)).save(p)
                frames.append({"timestamp_s": float(i * 5), "path": p})

            sub = select_frames_for_pose(frames, max_frames=4)
            self.assertEqual(len(sub), 4)

            res = analyze_posture_and_gaze(frames, max_frames=3)
            self.assertTrue(res["enabled"], msg=res.get("reason"))
            self.assertEqual(res["frames_processed"], 3)
            self.assertEqual(res["disclaimer"], NON_JUDGMENTAL_DISCLAIMER)

    def test_mediapipe_legacy_path_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f0.jpg"
            Image.new("RGB", (128, 128), color=(120, 120, 120)).save(p)
            frames = [{"timestamp_s": 0.0, "path": p}]

            landmarks = {i: MagicMock(x=0.5, y=0.5, visibility=0.9) for i in range(300)}
            landmarks[1] = MagicMock(x=0.50, y=0.45, visibility=0.95)
            landmarks[33] = MagicMock(x=0.40, y=0.40, visibility=0.95)
            landmarks[263] = MagicMock(x=0.60, y=0.40, visibility=0.95)
            landmarks[11] = MagicMock(x=0.35, y=0.70, visibility=0.90)
            landmarks[12] = MagicMock(x=0.65, y=0.71, visibility=0.90)

            fake_face_res = MagicMock()
            fake_face_res.multi_face_landmarks = [MagicMock(landmark=landmarks)]
            fake_pose_res = MagicMock()
            fake_pose_res.pose_landmarks = MagicMock(landmark=landmarks)

            fake_fm_ctx = MagicMock()
            fake_fm_ctx.__enter__.return_value.process.return_value = fake_face_res
            fake_pose_ctx = MagicMock()
            fake_pose_ctx.__enter__.return_value.process.return_value = fake_pose_res

            fake_mp = MagicMock()
            fake_mp.solutions.face_mesh.FaceMesh.return_value = fake_fm_ctx
            fake_mp.solutions.pose.Pose.return_value = fake_pose_ctx

            with patch.dict("sys.modules", {"mediapipe": fake_mp}):
                res = analyze_posture_and_gaze(frames, max_frames=1)
                self.assertTrue(res["enabled"])
                self.assertEqual(res["approx_camera_facing_pct"], 100.0)
                self.assertEqual(res["approx_level_posture_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
