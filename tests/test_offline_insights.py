"""Unit tests for offline heuristic insights fallback."""

from __future__ import annotations

import unittest

from src.nlp.insights_fallback import extract_offline_insights


class TestOfflineInsightsFallback(unittest.TestCase):
    def test_detects_unresolved_question_and_argument_cues(self) -> None:
        segments = [
            {
                "start": 0.0,
                "end": 10.0,
                "speaker": "Speaker 1",
                "text": "Benchmarks show p95 latency is 120 ms, so caching is our top priority.",
            },
            {
                "start": 10.0,
                "end": 18.0,
                "speaker": "Speaker 2",
                "text": "Maybe we should also consider changing the database engine sometime soon.",
            },
            {
                "start": 18.0,
                "end": 25.0,
                "speaker": "Speaker 1",
                "text": "Who is going to verify the rollback script before launch?",
            },
        ]
        res = extract_offline_insights(segments)
        self.assertEqual(res["source"], "offline-heuristic")
        self.assertEqual(len(res["unresolved_questions"]), 1)
        self.assertIn("[00:18] Speaker 1:", res["unresolved_questions"][0])
        self.assertGreaterEqual(len(res["important_points"]), 1)
        qualities = {a["quality"] for a in res["strong_and_weak_arguments"]}
        self.assertIn("strong", qualities)
        self.assertIn("weak", qualities)

    def test_answered_question_not_marked_unresolved(self) -> None:
        segments = [
            {"start": 0.0, "end": 5.0, "speaker": "Speaker 1", "text": "Can we ship on Friday?"},
            {"start": 5.0, "end": 10.0, "speaker": "Speaker 2", "text": "Yes, I will deploy after tests pass."},
        ]
        res = extract_offline_insights(segments)
        self.assertEqual(res["unresolved_questions"], [])

    def test_empty_segments(self) -> None:
        res = extract_offline_insights([])
        self.assertEqual(res["unresolved_questions"], [])
        self.assertEqual(res["important_points"], [])
        self.assertEqual(res["strong_and_weak_arguments"], [])


if __name__ == "__main__":
    unittest.main()
