"""Unit tests for grounded Slack/Teams recap and follow-up email generators."""

from __future__ import annotations

import unittest

from src.coaching.recap_generator import generate_followup_email, generate_slack_recap


class TestRecapGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.summary_data = {
            "summary": "Reviewed Q3 latency target and Redis caching plan.",
            "topics": ["api latency", "redis caching"],
            "decisions": ["Gate staging deploy on automated tests."],
        }
        self.action_items = [
            {
                "task": "Ship caching update",
                "owner": "Speaker 1",
                "deadline": "Friday",
                "timestamp": "00:12",
            }
        ]
        self.report = {"overall_score": 84.5, "grade": "B"}
        self.open_qs = ["[00:40] Speaker 2: Who verifies rollback?"]

    def test_slack_recap_contains_grounded_fields(self) -> None:
        slack = generate_slack_recap(
            self.summary_data,
            self.action_items,
            self.report,
            unresolved_questions=self.open_qs,
            balance_and_tone={"speaker_count": 2, "balance_score": 88.0, "tone_label": "collaborative"},
        )
        self.assertIn("84.5/100 (Grade B)", slack)
        self.assertIn("Talk Balance: 88.0/100", slack)
        self.assertIn("Speaker 1", slack)
        self.assertIn("Friday", slack)
        self.assertIn("Who verifies rollback?", slack)

    def test_followup_email_subject_and_sections(self) -> None:
        email = generate_followup_email(
            self.summary_data,
            self.action_items,
            self.report,
            unresolved_questions=self.open_qs,
        )
        self.assertTrue(email.startswith("Subject: Follow-up & Action Items — Api Latency / Redis Caching"))
        self.assertIn("Key Decisions:", email)
        self.assertIn("Action Items:", email)
        self.assertIn("Open Questions to Follow Up On:", email)


if __name__ == "__main__":
    unittest.main()
