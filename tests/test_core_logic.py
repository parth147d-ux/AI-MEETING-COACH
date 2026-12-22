"""Fast unit tests for core helpers, filler detection, speech metrics, rules, and rewriter."""

from __future__ import annotations

import unittest

from src.analysis.filler_detection import detect_fillers
from src.analysis.speech_metrics import compute_speech_metrics
from src.coaching.rewriter import generate_delivery_rewrites
from src.coaching.rules import evaluate_coaching_rules
from src.utils.helpers import format_timestamp, safe_divide


class TestCoreLogic(unittest.TestCase):
    def test_helpers_edge_cases(self) -> None:
        self.assertEqual(format_timestamp(-5), "00:00")
        self.assertEqual(format_timestamp(3723), "01:02:03")
        self.assertEqual(safe_divide(5, 0, default=42.0), 42.0)

    def test_filler_detection_and_speech_metrics(self) -> None:
        segments = [
            {"start": 0.0, "end": 10.0, "text": "Um, basically we should ship the API today, you know."},
            {"start": 10.0, "end": 20.0, "text": "Can everyone review the staging checklist before Friday?"},
        ]
        full_text = " ".join(s["text"] for s in segments)
        fillers = detect_fillers(full_text, segments=segments, duration_s=20.0)
        self.assertEqual(fillers["strict_filler_count"], 3)
        self.assertIn("um", fillers["strict_breakdown"])
        self.assertIn("basically", fillers["strict_breakdown"])
        self.assertIn("you know", fillers["strict_breakdown"])

        metrics = compute_speech_metrics(
            transcript={"text": full_text, "segments": segments, "duration": 20.0},
            audio_features={"duration_s": 20.0, "speech_duration_s": 16.0, "speech_ratio": 0.8},
            filler_stats=fillers,
        )
        self.assertEqual(metrics["question_count"], 1)
        self.assertGreater(metrics["wpm"], 0.0)
        self.assertEqual(len(metrics["segment_paces"]), 2)

    def test_coaching_rules_and_rewriter(self) -> None:
        segments = [
            {"start": 0.0, "end": 8.0, "text": "Um, maybe we should update the release notes sometime later."},
        ]
        rewrites = generate_delivery_rewrites(segments)
        self.assertEqual(len(rewrites), 1)
        self.assertNotIn("Um,", rewrites[0]["after"])

        findings = evaluate_coaching_rules(
            speech_metrics={"word_count": 100, "wpm": 195.0, "question_count": 0},
            filler_stats={"strict_filler_count": 6, "strict_fillers_per_min": 6.0, "strict_breakdown": {"um": 6}},
            audio_features={"pitch_std_hz": 12.0, "dynamic_range_db": 8.0, "expressiveness_score": 30.0, "speech_ratio": 0.94, "long_pause_count": 0},
            summary_data={"decisions": []},
            action_items=[],
        )
        severities = {f["category"]: f["severity"] for f in findings}
        self.assertEqual(severities["Speaking Pace"], "critical")
        self.assertEqual(severities["Clarity & Fillers"], "critical")


if __name__ == "__main__":
    unittest.main()
