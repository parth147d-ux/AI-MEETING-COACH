"""Action item, owner, deadline, and commitment extraction."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.nlp.summarizer import split_sentences
from src.utils.helpers import format_timestamp

ACTION_PATTERNS = [
    re.compile(r"\b(need to|have to|must|should|going to|will|let's|please)\b", re.I),
    re.compile(r"\b(action item|todo|to-do|follow up|follow-up|next step|assign|schedule|send|review|update|prepare|create|fix|share|check)\b", re.I),
]

DEADLINE_PATTERN = re.compile(
    r"\b(today|tomorrow|tonight|this week|next week|this month|next month|"
    r"by (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|eod|end of day|end of week|q[1-4])|"
    r"before (?:monday|tuesday|wednesday|thursday|friday|the meeting|launch)|"
    r"in \d+ (?:hours?|days?|weeks?))\b",
    re.I,
)

OWNER_PATTERN = re.compile(
    r"\b([A-Z][a-z]{1,20})\s+(?:will|should|needs? to|can you|to)\b"
)

URGENT_PATTERN = re.compile(
    r"\b(urgent|asap|immediately|critical|priority|blocker|right away|today|eod)\b",
    re.I,
)

TENTATIVE_PATTERN = re.compile(
    r"\b(maybe|perhaps|might want to|could probably|sometime later|not sure if we)\b",
    re.I,
)


def extract_action_items(
    transcript_text: str,
    segments: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extract structured action items with optional owner, deadline, and timestamp."""
    candidates: List[Dict[str, Any]] = []

    if segments:
        for seg in segments:
            seg_text = str(seg.get("text", "")).strip()
            start = float(seg.get("start", 0.0))
            seg_speaker = str(seg.get("speaker", "")).strip()
            for sent in split_sentences(seg_text):
                candidates.append({"sentence": sent, "start": start, "speaker": seg_speaker})
    else:
        for sent in split_sentences(transcript_text):
            candidates.append({"sentence": sent, "start": 0.0, "speaker": ""})

    items: List[Dict[str, Any]] = []
    seen_normalized: set[str] = set()

    for cand in candidates:
        sent = cand["sentence"]
        if not any(p.search(sent) for p in ACTION_PATTERNS):
            continue
        if TENTATIVE_PATTERN.search(sent):
            continue
        # Skip pure questions unless phrased as a request ("can you ...")
        if sent.endswith("?") and not re.search(r"\b(can you|could you|will you|please)\b", sent, re.I):
            continue

        norm = re.sub(r"\W+", " ", sent.lower()).strip()
        if norm in seen_normalized or len(norm) < 8:
            continue
        seen_normalized.add(norm)

        owner_match = OWNER_PATTERN.search(sent)
        if owner_match:
            owner = owner_match.group(1)
        elif re.search(r"\b(I'll|I will|I need to|I should)\b", sent, re.I):
            owner = cand["speaker"] or "Speaker (Self)"
        elif re.search(r"\b(we'll|we will|we need to|we should|let's)\b", sent, re.I):
            owner = "Team"
        else:
            owner = "Unassigned"

        deadline_match = DEADLINE_PATTERN.search(sent)
        deadline = deadline_match.group(0) if deadline_match else "Unspecified"

        priority = "High" if URGENT_PATTERN.search(sent) else "Normal"

        items.append(
            {
                "task": sent,
                "owner": owner,
                "deadline": deadline,
                "priority": priority,
                "start": round(float(cand["start"]), 2),
                "timestamp": format_timestamp(float(cand["start"])),
            }
        )

    return items
