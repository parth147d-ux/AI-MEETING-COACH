"""Stage 3 tests: Gemini & Ollama providers, error/rate-limit handling, and 10-point LLM coach."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import requests

from src.coaching.llm_coach import generate_llm_coaching
from src.llm.provider import (
    GeminiProvider,
    LLMProviderError,
    OllamaProvider,
    create_llm_provider,
)


class TestStage3LLMProvidersAndCoach(unittest.TestCase):
    def test_missing_gemini_key_and_unavailable_ollama(self) -> None:
        old_key = os.environ.pop("GEMINI_API_KEY", None)
        try:
            gem = GeminiProvider()
            self.assertFalse(gem.is_available()["available"])
            with self.assertRaises(LLMProviderError):
                gem.generate_text("hello")

            oll = OllamaProvider(base_url="http://127.0.0.1:59999", model="qwen2.5:3b")
            self.assertFalse(oll.is_available()["available"])

            res = generate_llm_coaching(
                segments=[{"start": 0.0, "end": 5.0, "speaker": "Speaker 1", "text": "Hello."}],
                speaker_reports=[{"speaker": "Speaker 1", "talk_share_pct": 100.0, "wpm": 120.0}],
                provider_name="ollama",
                provider_instance=oll,
            )
            self.assertFalse(res["enabled"])
            self.assertEqual(res["status"], "unavailable")
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key

    @patch("src.llm.provider.time.sleep", return_value=None)
    @patch("src.llm.provider.requests.post")
    def test_gemini_rate_limit_retry_and_coaching_parse(self, mock_post: MagicMock, _sleep: MagicMock) -> None:
        os.environ["GEMINI_API_KEY"] = "test-only-dummy-key"
        try:
            rate_limit_resp = MagicMock()
            rate_limit_resp.status_code = 429

            sample_payload = {
                "executive_summary": "Speaker 1 proposed moving tests before deploy [00:00].",
                "topic_summaries": [{"topic": "Testing", "timestamp": "00:00", "summary": "Agreed on staging tests."}],
                "key_decisions": ["Run automated tests before deploy [00:00]."],
                "action_items": [{"task": "Update API docs", "owner": "Speaker 1", "deadline": "Friday", "evidence_timestamp": "00:05"}],
                "unresolved_questions": ["Who verifies staging latency?"],
                "important_points": ["Staging tests block deploy."],
                "strong_and_weak_arguments": [
                    {"speaker": "Speaker 1", "quality": "strong", "observed_evidence": "[00:00]", "ai_interpretation": "Clear risk mitigation."}
                ],
                "missed_opportunities": ["No target time specified on Friday."],
                "persuasive_communication_analysis": {
                    "argument_structure": "Direct problem-solution framing.",
                    "logical_consistency": "Consistent.",
                    "evidence_support": "Referenced past test passes.",
                    "objection_handling": "Invited questions.",
                    "reasoning_improvements": ["Quantify expected test coverage."],
                    "phrasing_rewrites": [{"timestamp": "00:00", "before": "Um, run tests.", "after": "Let's gate staging on unit tests.", "why": "Decisive"}],
                },
                "speaker_insights": [
                    {"speaker": "Speaker 1", "observed_behaviour": "Led proposal [00:00].", "ai_interpretation": "Clear framing.", "recommended_next_step": "Specify deadline."}
                ],
            }

            ok_resp = MagicMock()
            ok_resp.status_code = 200
            ok_resp.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": json.dumps(sample_payload)}]}}]
            }

            mock_post.side_effect = [rate_limit_resp, ok_resp]
            res = generate_llm_coaching(
                segments=[{"id": 0, "start": 0.0, "end": 10.0, "speaker": "Speaker 1", "text": "Um, run tests by Friday."}],
                speaker_reports=[{"speaker": "Speaker 1", "talk_share_pct": 100.0, "wpm": 130.0}],
                provider_name="gemini",
            )
            self.assertTrue(res["enabled"])
            self.assertEqual(res["provider"], "gemini")
            self.assertEqual(len(res["analysis"]["key_decisions"]), 1)
            self.assertEqual(len(res["analysis"]["strong_and_weak_arguments"]), 1)
        finally:
            os.environ.pop("GEMINI_API_KEY", None)

    @patch("src.llm.provider.requests.get")
    @patch("src.llm.provider.requests.post")
    def test_ollama_success_path(self, mock_post: MagicMock, mock_get: MagicMock) -> None:
        tags_resp = MagicMock()
        tags_resp.status_code = 200
        tags_resp.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}
        mock_get.return_value = tags_resp

        chat_resp = MagicMock()
        chat_resp.status_code = 200
        chat_resp.json.return_value = {
            "message": {
                "content": json.dumps(
                    {
                        "executive_summary": "Local Ollama summary [00:00].",
                        "key_decisions": ["Proceed locally."],
                    }
                )
            }
        }
        mock_post.return_value = chat_resp

        prov = create_llm_provider("ollama", model_name="qwen2.5:3b")
        assert prov is not None
        res = generate_llm_coaching(
            segments=[{"start": 0.0, "end": 4.0, "speaker": "Speaker 1", "text": "Proceed locally."}],
            speaker_reports=[{"speaker": "Speaker 1", "talk_share_pct": 100.0, "wpm": 120.0}],
            provider_instance=prov,
        )
        self.assertTrue(res["enabled"])
        self.assertEqual(res["provider"], "ollama")
        self.assertEqual(res["analysis"]["executive_summary"], "Local Ollama summary [00:00].")

    def test_provider_off_mode(self) -> None:
        self.assertIsNone(create_llm_provider("off"))


if __name__ == "__main__":
    unittest.main()
