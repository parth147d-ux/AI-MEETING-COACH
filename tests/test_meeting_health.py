"""Unit tests for meeting readiness and action-item completeness scoring."""

from __future__ import annotations

import unittest

from src.analysis.meeting_health import evaluate_meeting_health


class TestMeetingHealth(unittest.TestCase):
    def test_actionable_meeting_scores_high(self) -> None:
        res = evaluate_meeting_health(
            summary_data={"decisions": ["Ship Redis caching before launch."]},
            action_items=[
                {"task": "Deploy cache", "owner": "Speaker 1", "deadline": "Friday"},
                {"task": "Verify tests", "owner": "Speaker 2", "deadline": "Thursday"},
            ],
            unresolved_questions=[],
        )
        self.assertEqual(res["status"], "actionable")
        self.assertEqual(res["readiness_score"], 100.0)
        self.assertEqual(res["owner_coverage_pct"], 100.0)
        self.assertEqual(res["deadline_coverage_pct"], 100.0)

    def test_discussion_only_meeting_flags_gaps(self) -> None:
        res = evaluate_meeting_health(
            summary_data={"decisions": []},
            action_items=[],
            unresolved_questions=["[00:20] Speaker 1: Who owns rollout?"],
        )
        self.assertEqual(res["status"], "discussion_only")
        self.assertLess(res["readiness_score"], 45.0)
        self.assertGreaterEqual(len(res["checklist"]), 2)

    def test_partial_ownership_and_deadlines(self) -> None:
        res = evaluate_meeting_health(
            summary_data={"decisions": ["Proceed with beta."]},
            action_items=[
                {"task": "Update docs", "owner": "Unassigned", "deadline": "Unspecified"},
                {"task": "Run load test", "owner": "Speaker 1", "deadline": "Friday"},
            ],
        )
        self.assertEqual(res["owner_coverage_pct"], 50.0)
        self.assertEqual(res["deadline_coverage_pct"], 50.0)
        self.assertEqual(res["unowned_count"], 1)
        self.assertEqual(res["undated_count"], 1)


if __name__ == "__main__":
    unittest.main()
