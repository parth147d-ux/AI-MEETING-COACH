"""Unit tests for speaking-time balance and collaborative vs. directive tone analysis."""

from __future__ import annotations

import unittest

from src.analysis.balance_and_tone import analyze_balance_and_tone


class TestBalanceAndTone(unittest.TestCase):
    def test_balanced_collaborative_meeting(self) -> None:
        segments = [
            {"speaker": "Speaker 1", "text": "Good point! Let's review our plan together. What do you think?"},
            {"speaker": "Speaker 2", "text": "Makes sense, thank you. We can agree on Friday."},
        ]
        reports = [
            {"speaker": "Speaker 1", "talk_share_pct": 52.0},
            {"speaker": "Speaker 2", "talk_share_pct": 48.0},
        ]
        res = analyze_balance_and_tone(segments, reports)
        self.assertGreater(res["balance_score"], 90.0)
        self.assertEqual(res["tone_label"], "collaborative")
        self.assertGreater(res["collaborative_cue_count"], res["directive_cue_count"])

    def test_dominated_directive_meeting(self) -> None:
        segments = [
            {"speaker": "Speaker 1", "text": "You must finish immediately. It is mandatory and required ASAP."},
            {"speaker": "Speaker 2", "text": "Okay."},
        ]
        reports = [
            {"speaker": "Speaker 1", "talk_share_pct": 90.0},
            {"speaker": "Speaker 2", "talk_share_pct": 10.0},
        ]
        res = analyze_balance_and_tone(segments, reports)
        self.assertLess(res["balance_score"], 30.0)
        self.assertEqual(res["tone_label"], "directive")
        self.assertIn("Speaker 1", res["balance_note"])


if __name__ == "__main__":
    unittest.main()
