"""Headless CLI for AI Meeting Coach — batch analysis & JSON/Markdown reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.coaching.feedback import format_coaching_markdown
from src.pipeline import analyze_media, analyze_transcript_bundle


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a meeting video/audio recording or transcript file."
    )
    parser.add_argument("input", help="Path to media file (.mp4/.mp3/.wav/...) or .txt transcript")
    parser.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--interval", type=float, default=5.0, help="Frame sample interval (s)")
    parser.add_argument("--min-speakers", type=int, default=1)
    parser.add_argument("--max-speakers", type=int, default=4)
    parser.add_argument("--ai-provider", default="auto", choices=["auto", "gemini", "ollama", "off"])
    parser.add_argument("--ai-model", default=None)
    parser.add_argument("--ocr", action="store_true", help="Enable offline EasyOCR on video frames")
    parser.add_argument("--mediapipe", action="store_true", help="Enable offline MediaPipe posture/gaze cues")
    parser.add_argument("--slides", nargs="*", default=None, help="Optional slide image paths for OCR")
    parser.add_argument("--duration", type=float, default=60.0, help="Estimated duration (s) for .txt input")
    parser.add_argument("--out-dir", default="data/reports", help="Output directory for JSON and Markdown")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise FileNotFoundError(f"Input not found: {src}")

    if src.suffix.lower() == ".txt":
        text = src.read_text(encoding="utf-8").strip()
        bundle = analyze_transcript_bundle(
            transcript={
                "text": text,
                "language": "en",
                "duration": args.duration,
                "segments": [{"id": 0, "start": 0.0, "end": args.duration, "text": text, "speaker": "Speaker 1"}],
            },
            audio_features={
                "duration_s": args.duration,
                "speech_duration_s": args.duration * 0.8,
                "speech_ratio": 0.8,
                "pause_count": 0,
                "long_pause_count": 0,
                "pitch_std_hz": 0.0,
                "dynamic_range_db": 0.0,
                "expressiveness_score": 50.0,
            },
            ai_provider=args.ai_provider,
            ai_model=args.ai_model,
            slide_image_paths=args.slides,
        )
    else:
        bundle = analyze_media(
            src,
            whisper_model=args.model,
            sample_interval_s=args.interval,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            ai_provider=args.ai_provider,
            ai_model=args.ai_model,
            enable_ocr=args.ocr,
            enable_mediapipe=args.mediapipe,
            slide_image_paths=args.slides,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{src.stem}_report.json"
    md_path = out_dir / f"{src.stem}_report.md"

    json_path.write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    md_text = format_coaching_markdown(
        bundle["report"], bundle["summary_data"], bundle["action_items"]
    )
    md_path.write_text(md_text, encoding="utf-8")

    print(f"Score: {bundle['report']['overall_score']}/100 (Grade {bundle['report']['grade']})")
    print(f"Speakers detected: {bundle['diarization'].get('speaker_count', 1)}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
