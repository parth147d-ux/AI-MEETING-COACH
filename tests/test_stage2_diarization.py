"""Stage 2 tests: Speaker diarization bounds, single-speaker fast-path, and per-speaker coach."""

from __future__ import annotations

import unittest

import numpy as np

from src.audio.diarization import estimate_speaker_turns
from src.coaching.speaker_coach import evaluate_speakers


class TestStage2DiarizationAndSpeakerCoach(unittest.TestCase):
    def test_single_speaker_fastpath_skips_splitting(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        audio = np.tile((0.25 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32), 3)
        segments = [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "Um, hello team."},
            {"id": 1, "start": 1.0, "end": 2.0, "text": "Today we review goals."},
            {"id": 2, "start": 2.0, "end": 3.0, "text": "Any questions?"},
        ]
        res = estimate_speaker_turns(audio, sr, segments, min_speakers=1, max_speakers=1)
        self.assertEqual(res["speaker_count"], 1)
        self.assertEqual(res["method"], "single-speaker-fastpath")
        self.assertTrue(all(s["speaker"] == "Speaker 1" for s in res["segments"]))

    def test_multi_speaker_clustering_and_per_speaker_reports(self) -> None:
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        voice_a = (0.3 * np.sin(2 * np.pi * 120.0 * t) + 0.1 * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
        voice_b = (0.3 * np.sin(2 * np.pi * 290.0 * t) + 0.2 * np.sin(2 * np.pi * 870.0 * t)).astype(np.float32)
        audio = np.concatenate([voice_a, voice_b, voice_a, voice_b])
        segments = [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "Um, we should deploy the API by Friday."},
            {"id": 1, "start": 1.0, "end": 2.0, "text": "Good point, can you share the test results first?"},
            {"id": 2, "start": 2.0, "end": 3.0, "text": "Yes, I will send the benchmark report today."},
            {"id": 3, "start": 3.0, "end": 4.0, "text": "Makes sense, let us proceed after review."},
        ]
        res = estimate_speaker_turns(
            audio, sr, segments, min_speakers=2, max_speakers=3, prefer_pyannote=False
        )
        self.assertGreaterEqual(res["speaker_count"], 2)
        reports = evaluate_speakers(res["segments"], audio=audio, sr=sr)
        self.assertEqual(len(reports), res["speaker_count"])
        for rep in reports:
            self.assertRegex(rep["speaker"], r"^Speaker \d+$")
            self.assertGreater(rep["talk_share_pct"], 0.0)
            self.assertIn("disclaimer", rep)


if __name__ == "__main__":
    unittest.main()
