"""Unit tests for SRT and plain-text transcript exporters."""

from __future__ import annotations

import unittest

from src.utils.exporters import (
    export_segments_to_srt,
    export_segments_to_txt,
    export_segments_to_vtt,
)


class TestExporters(unittest.TestCase):
    def test_srt_export_format(self) -> None:
        segments = [
            {"start": 0.0, "end": 4.25, "speaker": "Speaker 1", "text": "Hello team."},
            {"start": 65.5, "end": 70.0, "speaker": "Speaker 2", "text": "Good point."},
        ]
        srt = export_segments_to_srt(segments)
        self.assertIn("00:00:00,000 --> 00:00:04,250", srt)
        self.assertIn("[Speaker 1] Hello team.", srt)
        self.assertIn("00:01:05,500 --> 00:01:10,000", srt)
        self.assertIn("[Speaker 2] Good point.", srt)

    def test_vtt_export_format(self) -> None:
        segments = [
            {"start": 0.0, "end": 4.25, "speaker": "Speaker 1", "text": "Hello team."},
        ]
        vtt = export_segments_to_vtt(segments)
        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("00:00:00.000 --> 00:00:04.250", vtt)
        self.assertIn("<v Speaker 1>Hello team.", vtt)
        self.assertEqual(export_segments_to_vtt([]), "")

    def test_txt_export_and_empty_input(self) -> None:
        segments = [
            {"start": 12.0, "end": 18.0, "speaker": "Speaker 1", "text": "Let's ship by Friday."},
            {"start": 18.0, "end": 19.0, "speaker": "Speaker 2", "text": "   "},
        ]
        txt = export_segments_to_txt(segments)
        self.assertEqual(txt.strip(), "[00:12] Speaker 1: Let's ship by Friday.")
        self.assertEqual(export_segments_to_srt([]), "")
        self.assertEqual(export_segments_to_txt([]), "")


if __name__ == "__main__":
    unittest.main()
