"""Zero-LLM, evidence-grounded offline insights for questions, arguments, and key points."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.utils.helpers import format_timestamp

ANSWER_CUES = re.compile(
    r"\b(yes|no|yeah|sure|confirmed|agreed|decided|we will|i will|i'll|we'll|"
    r"because|currently|averaging|target is|it's|that's|\d+%|\d+\s*(?:ms|s|days?|weeks?|hours?))\b",
    flags=re.IGNORECASE,
)

EVIDENCE_CUES = re.compile(
    r"(\b\d+(?:\.\d+)?\s*(?:%|ms|s|sec|seconds?|min|minutes?|hours?|days?|weeks?|k|m|x)\b|"
    r"\b(benchmark|data|metric|measured|tested|report|results?|evidence|p95|latency|revenue|cost)\b)",
    flags=re.IGNORECASE,
)

HEDGE_CUES = re.compile(
    r"\b(maybe|probably|perhaps|i guess|sort of|kind of|might want to|not sure|assume)\b",
    flags=re.IGNORECASE,
)

IMPORTANT_CUES = re.compile(
    r"\b(target|deadline|blocker|risk|priority|critical|budget|launch|release|"
    r"decided|agreed|milestone|trade-off|tradeoff|latency|revenue|cost|customer)\b",
    flags=re.IGNORECASE,
)


def extract_offline_insights(
    segments: List[Dict[str, Any]],
    max_items: int = 6,
) -> Dict[str, Any]:
    """Derive grounded unresolved questions, key points, and argument cues without an LLM.

    Every entry cites its exact `[MM:SS]` timestamp and speaker label from the transcript.
    """
    if not segments:
        return {
            "source": "offline-heuristic",
            "unresolved_questions": [],
            "important_points": [],
            "strong_and_weak_arguments": [],
        }

    unresolved_questions: List[str] = []
    important_points: List[str] = []
    arguments: List[Dict[str, str]] = []

    for idx, seg in enumerate(segments):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        ts = seg.get("timestamp") or format_timestamp(float(seg.get("start", 0.0)))
        speaker = str(seg.get("speaker", "Speaker 1"))

        # 1. Unresolved questions: question with no answer cue in the next 1-2 segments
        if "?" in text:
            next_window = " ".join(
                str(s.get("text", "")) for s in segments[idx + 1 : idx + 3]
            )
            if not next_window.strip() or not ANSWER_CUES.search(next_window):
                unresolved_questions.append(f"[{ts}] {speaker}: {text}")

        # 2. Important discussion points: high-signal nouns/metrics
        if IMPORTANT_CUES.search(text) or EVIDENCE_CUES.search(text):
            if len(important_points) < max_items:
                important_points.append(f"[{ts}] {speaker}: {text}")

        # 3. Strong vs. weak argument cues (strictly separating evidence from interpretation)
        has_evidence = bool(EVIDENCE_CUES.search(text))
        has_hedge = bool(HEDGE_CUES.search(text))
        if has_evidence and len(arguments) < max_items:
            arguments.append(
                {
                    "speaker": speaker,
                    "quality": "strong",
                    "observed_evidence": f'[{ts}] "{text}"',
                    "ai_interpretation": (
                        "Heuristic cue: statement references concrete metrics, tests, or "
                        "observable facts rather than ungrounded opinion."
                    ),
                }
            )
        elif has_hedge and not has_evidence and len(text.split()) >= 6 and len(arguments) < max_items:
            arguments.append(
                {
                    "speaker": speaker,
                    "quality": "weak",
                    "observed_evidence": f'[{ts}] "{text}"',
                    "ai_interpretation": (
                        "Heuristic cue: statement uses hedging language without citing "
                        "supporting data, owner, or clear timeframe."
                    ),
                }
            )

    return {
        "source": "offline-heuristic",
        "unresolved_questions": unresolved_questions[:max_items],
        "important_points": important_points[:max_items],
        "strong_and_weak_arguments": arguments[:max_items],
    }
