"""Automated unit and integration tests for AI Meeting Coach."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from src.analysis.filler_detection import detect_fillers
from src.analysis.speech_metrics import compute_speech_metrics
from src.audio.cnn_classifier import (
    classify_acoustic_delivery_cnn,
    classify_visual_frames_cnn,
)
from src.audio.diarization import estimate_speaker_turns
from src.audio.features import extract_audio_features
from src.audio.preprocess import extract_audio_to_wav, load_audio
from src.coaching.feedback import format_coaching_markdown, generate_coaching_report
from src.coaching.rewriter import generate_delivery_rewrites
from src.nlp.action_items import extract_action_items
from src.nlp.summarizer import segment_topic_chapters, summarize_meeting
from src.pipeline import analyze_transcript_bundle
from src.utils.helpers import format_timestamp, is_audio_file, is_video_file, safe_divide
from src.video.visual_analysis import analyze_frames


class TestHelpers(unittest.TestCase):
    def test_format_timestamp(self) -> None:
        self.assertEqual(format_timestamp(0), "00:00")
        self.assertEqual(format_timestamp(65), "01:05")
        self.assertEqual(format_timestamp(3661), "01:01:01")

    def test_safe_divide(self) -> None:
        self.assertEqual(safe_divide(10, 2), 5.0)
        self.assertEqual(safe_divide(10, 0, default=-1.0), -1.0)

    def test_media_extensions(self) -> None:
        self.assertTrue(is_video_file("meeting.MP4"))
        self.assertFalse(is_video_file("meeting.wav"))
        self.assertTrue(is_audio_file("meeting.wav"))
        self.assertFalse(is_audio_file("meeting.mp4"))


class TestAudioAndDiarization(unittest.TestCase):
    def test_extract_features_with_pause_and_pitch(self) -> None:
        sr = 16000
        t1 = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
        tone1 = 0.3 * np.sin(2 * np.pi * 150.0 * t1)
        silence = np.zeros(int(sr * 1.8), dtype=np.float32)
        t2 = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
        tone2 = 0.4 * np.sin(2 * np.pi * 210.0 * t2)
        waveform = np.concatenate([tone1, silence, tone2]).astype(np.float32)

        feats = extract_audio_features(waveform, sr=sr)
        self.assertAlmostEqual(feats["duration_s"], 4.8, places=1)
        self.assertGreaterEqual(feats["pause_count"], 1)
        self.assertGreaterEqual(feats["long_pause_count"], 1)
        self.assertGreater(feats["pitch_mean_hz"], 100.0)
        self.assertGreater(feats["expressiveness_score"], 0.0)

    def test_empty_audio_features(self) -> None:
        feats = extract_audio_features(np.array([], dtype=np.float32), sr=16000)
        self.assertEqual(feats["duration_s"], 0.0)
        self.assertEqual(feats["pause_count"], 0)

    def test_wav_preprocess_without_ffmpeg(self) -> None:
        sr = 16000
        tone = (0.2 * np.sin(2 * np.pi * 180.0 * np.linspace(0, 1.0, sr))).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            src_wav = Path(tmp) / "input.wav"
            out_wav = Path(tmp) / "out_16k.wav"
            sf.write(str(src_wav), tone, sr)

            extracted = extract_audio_to_wav(src_wav, output_wav_path=out_wav)
            self.assertTrue(extracted.exists())
            loaded, loaded_sr = load_audio(extracted, sample_rate=16000)
            self.assertEqual(loaded_sr, 16000)
            self.assertEqual(len(loaded), sr)

    def test_acoustic_speaker_clustering_distinguishes_two_voices(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        low_voice = (0.3 * np.sin(2 * np.pi * 120.0 * t) + 0.1 * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
        high_voice = (0.3 * np.sin(2 * np.pi * 290.0 * t) + 0.2 * np.sin(2 * np.pi * 870.0 * t)).astype(np.float32)
        audio = np.concatenate([low_voice, high_voice, low_voice, high_voice])
        segments = [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "Opening update from speaker one."},
            {"id": 1, "start": 1.0, "end": 2.0, "text": "Response from speaker two here."},
            {"id": 2, "start": 2.0, "end": 3.0, "text": "Follow up point from speaker one."},
            {"id": 3, "start": 3.0, "end": 4.0, "text": "Closing confirmation from speaker two."},
        ]
        res = estimate_speaker_turns(audio, sr, segments)
        self.assertGreaterEqual(res["speaker_count"], 2)
        self.assertEqual(len(res["segments"]), 4)
        self.assertGreaterEqual(len(res["speaker_stats"]), 2)


class TestVisualAnalysis(unittest.TestCase):
    def test_analyze_frames_lighting_and_scene_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "f1.jpg"
            p2 = Path(tmp) / "f2.jpg"
            img_dark = Image.new("RGB", (64, 64), color=(20, 20, 20))
            img_bright = Image.new("RGB", (64, 64), color=(180, 180, 180))
            img_dark.save(p1)
            img_bright.save(p2)

            res = analyze_frames(
                [
                    {"timestamp_s": 0.0, "path": p1, "image": img_dark},
                    {"timestamp_s": 5.0, "path": p2, "image": img_bright},
                ]
            )
            self.assertTrue(res["available"])
            self.assertEqual(res["frames_analyzed"], 2)
            self.assertEqual(len(res["scene_changes"]), 1)

            vcnn = classify_visual_frames_cnn([{"path": p2}], prefer_gpu=False)
            self.assertTrue(vcnn["enabled"])
            self.assertEqual(vcnn["model_type"], "pytorch-2d-cnn")

    def test_acoustic_cnn_classifier(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = (0.3 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
        res = classify_acoustic_delivery_cnn(
            audio,
            sr=sr,
            audio_features={"expressiveness_score": 70.0, "speech_ratio": 0.75, "long_pause_count": 0},
            prefer_gpu=False,
        )
        self.assertTrue(res["enabled"])
        self.assertEqual(res["delivery_style"], "assertive_expressive")


class TestNLPRewriterPipelineAndCLI(unittest.TestCase):
    def test_topic_chapters_and_rewrites(self) -> None:
        segments = [
            {"id": 0, "start": 0.0, "end": 10.0, "text": "Um, maybe we should talk about database indexing and SQL latency."},
            {"id": 1, "start": 10.0, "end": 20.0, "text": "The PostgreSQL query plan shows sequential scans on orders."},
            {"id": 2, "start": 20.0, "end": 30.0, "text": "Now switching to frontend marketing design and hero banner typography."},
            {"id": 3, "start": 30.0, "end": 40.0, "text": "Basically, Figma colors need higher contrast for mobile accessibility."},
        ]
        chapters = segment_topic_chapters(segments)
        self.assertGreaterEqual(len(chapters), 1)

        rewrites = generate_delivery_rewrites(segments)
        self.assertGreaterEqual(len(rewrites), 2)
        self.assertNotIn("Um,", rewrites[0]["after"])

    def test_pipeline_bundle_and_telemetry(self) -> None:
        segments = [
            {
                "id": 0,
                "start": 0.0,
                "end": 12.0,
                "text": "Hi everyone, um, today we need to finalize the Q3 launch timeline. We decided to use automated tests.",
            },
            {
                "id": 1,
                "start": 12.0,
                "end": 24.0,
                "text": "Basically, Parth will update the API documentation by Friday. Can you review the checklist tomorrow?",
            },
        ]
        full_text = " ".join(s["text"] for s in segments)
        bundle = analyze_transcript_bundle(
            transcript={"text": full_text, "language": "en", "duration": 24.0, "segments": segments},
            audio_features={
                "duration_s": 24.0,
                "speech_duration_s": 20.0,
                "speech_ratio": 0.833,
                "pause_count": 1,
                "long_pause_count": 0,
                "pitch_std_hz": 28.0,
                "dynamic_range_db": 18.0,
                "expressiveness_score": 67.1,
            },
        )
        self.assertIn(bundle["report"]["grade"], {"A", "B", "C", "D"})
        self.assertGreater(bundle["telemetry"]["timings_ms"]["total_ms"], 0.0)
        self.assertTrue(any(a["owner"] == "Parth" for a in bundle["action_items"]))
        md = format_coaching_markdown(bundle["report"], bundle["summary_data"], bundle["action_items"])
        self.assertIn("# AI Meeting Coach Report", md)

    def test_cli_transcript_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            txt_file = tmp_path / "sample_meeting.txt"
            txt_file.write_text(
                "Um, today Parth will deploy the backend service by Friday. We agreed to run unit tests first.",
                encoding="utf-8",
            )
            out_dir = tmp_path / "reports"
            proc = subprocess.run(
                [sys.executable, "cli.py", str(txt_file), "--out-dir", str(out_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            json_report = out_dir / "sample_meeting_report.json"
            md_report = out_dir / "sample_meeting_report.md"
            self.assertTrue(json_report.exists())
            self.assertTrue(md_report.exists())
            parsed = json.loads(json_report.read_text(encoding="utf-8"))
            self.assertIn("report", parsed)


if __name__ == "__main__":
    unittest.main()
