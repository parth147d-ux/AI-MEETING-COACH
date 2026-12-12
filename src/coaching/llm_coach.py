"""LLM-powered 10-point meeting intelligence & persuasive communication coaching."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from src.llm.provider import (
    BaseLLMProvider,
    LLMProviderError,
    create_llm_provider,
    parse_json_response,
)
from src.utils.config import get_logger
from src.utils.helpers import format_timestamp

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an objective, evidence-grounded executive communication and meeting analyst.
STRICT RULES:
1. Never hallucinate facts, commitments, deadlines, or participant names.
2. Refer to participants strictly by their transcript labels (e.g., Speaker 1, Speaker 2) unless a name is explicitly spoken in the text.
3. Every major conclusion must trace back to observed transcript quotes or timestamps [MM:SS].
4. Clearly separate observed behaviour from AI interpretation.
5. Output ONLY valid JSON matching the requested schema."""


def _build_transcript_prompt(
    segments: List[Dict[str, Any]],
    speaker_reports: List[Dict[str, Any]],
    ocr_texts: Optional[List[Dict[str, Any]]] = None,
    max_chars: int = 10000,
) -> str:
    lines: List[str] = []
    for seg in segments:
        ts = seg.get("timestamp") or format_timestamp(float(seg.get("start", 0.0)))
        spk = seg.get("speaker", "Speaker 1")
        txt = str(seg.get("text", "")).strip()
        if txt:
            lines.append(f"[{ts}] {spk}: {txt}")
    transcript_block = "\n".join(lines)[:max_chars]

    metrics_compact = [
        {
            "speaker": s.get("speaker"),
            "talk_share_pct": s.get("talk_share_pct"),
            "wpm": s.get("wpm"),
            "strict_fillers": s.get("strict_filler_count"),
            "questions_asked": s.get("questions_asked"),
        }
        for s in speaker_reports
    ]

    slide_block = ""
    if ocr_texts:
        snippets = [
            f"[{o.get('timestamp', 'slide')}] {o.get('text', '')[:250]}"
            for o in ocr_texts[:5]
            if o.get("text")
        ]
        if snippets:
            slide_block = "\n\nExtracted Slide/Visual Text:\n" + "\n".join(snippets)

    schema_desc = {
        "executive_summary": "Concise grounded summary of the meeting.",
        "topic_summaries": [
            {"topic": "Topic title", "timestamp": "MM:SS", "summary": "What was discussed and observed."}
        ],
        "key_decisions": ["Decision grounded in transcript [MM:SS]"],
        "action_items": [
            {"task": "...", "owner": "Speaker 1 or explicit name", "deadline": "Explicit deadline or Unspecified", "evidence_timestamp": "MM:SS"}
        ],
        "unresolved_questions": ["Question raised without clear resolution [MM:SS]"],
        "important_points": ["Key takeaway grounded in transcript"],
        "strong_and_weak_arguments": [
            {
                "speaker": "Speaker 1",
                "quality": "strong or weak",
                "observed_evidence": "Quote or timestamp [MM:SS]",
                "ai_interpretation": "Why the argument succeeded or lacked evidence/logic",
            }
        ],
        "missed_opportunities": ["Missed chance to clarify, ask questions, or summarize [MM:SS]"],
        "persuasive_communication_analysis": {
            "argument_structure": "...",
            "logical_consistency": "...",
            "evidence_support": "...",
            "objection_handling": "...",
            "reasoning_improvements": ["Actionable reasoning tip"],
            "phrasing_rewrites": [
                {"timestamp": "MM:SS", "before": "Original phrasing", "after": "Stronger phrasing", "why": "..."}
            ],
        },
        "speaker_insights": [
            {
                "speaker": "Speaker 1",
                "observed_behaviour": "Factual summary of participation, pace, questions, arguments",
                "ai_interpretation": "Approximate coaching interpretation clearly marked as interpretation",
                "recommended_next_step": "Specific improvement with phrasing example",
            }
        ],
    }

    return (
        "Analyze this timestamped meeting transcript, speaker metrics, and optional slide text.\n"
        "Return JSON strictly following this schema:\n"
        f"{json.dumps(schema_desc, indent=2)}\n\n"
        f"Observed Speaker Metrics:\n{json.dumps(metrics_compact)}\n"
        f"{slide_block}\n\n"
        f"Transcript:\n{transcript_block}"
    )


def generate_llm_coaching(
    segments: List[Dict[str, Any]],
    speaker_reports: List[Dict[str, Any]],
    provider_name: str = "auto",
    model_name: Optional[str] = None,
    ocr_texts: Optional[List[Dict[str, Any]]] = None,
    provider_instance: Optional[BaseLLMProvider] = None,
) -> Dict[str, Any]:
    """Run configurable LLM coaching (Gemini or Ollama) with strict grounding & fallback."""
    if not segments:
        return {
            "enabled": False,
            "provider": provider_name,
            "status": "skipped",
            "reason": "No transcript segments available for AI coaching.",
            "analysis": {},
        }

    try:
        provider = provider_instance or create_llm_provider(
            provider_name=provider_name,
            model_name=model_name,
        )
    except ValueError as exc:
        return {
            "enabled": False,
            "provider": provider_name,
            "status": "error",
            "reason": str(exc),
            "analysis": {},
        }

    if provider is None:
        return {
            "enabled": False,
            "provider": provider_name,
            "status": "offline",
            "reason": (
                "No AI LLM provider active (provider set to 'off', or neither GEMINI_API_KEY "
                "nor a running local Ollama model was detected). Deterministic offline coaching remains active."
            ),
            "analysis": {},
        }

    avail = provider.is_available()
    if not avail.get("available"):
        return {
            "enabled": False,
            "provider": provider.provider_name,
            "model": provider.model,
            "status": "unavailable",
            "reason": avail.get("reason", "Provider unavailable."),
            "analysis": {},
        }

    prompt = _build_transcript_prompt(segments, speaker_reports, ocr_texts=ocr_texts)
    try:
        raw = provider.generate_text(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.2,
            json_mode=True,
        )
        parsed = parse_json_response(raw)
        normalized = _normalize_analysis(parsed)
        return {
            "enabled": True,
            "provider": provider.provider_name,
            "model": provider.model,
            "status": "ok",
            "reason": "",
            "analysis": normalized,
        }
    except (LLMProviderError, json.JSONDecodeError, Exception) as exc:
        logger.warning("LLM coaching failed (%s): %s", provider.provider_name, exc)
        return {
            "enabled": False,
            "provider": provider.provider_name,
            "model": provider.model,
            "status": "error",
            "reason": str(exc),
            "analysis": {},
        }


def _normalize_analysis(data: Dict[str, Any]) -> Dict[str, Any]:
    persuasive = data.get("persuasive_communication_analysis") or {}
    if not isinstance(persuasive, dict):
        persuasive = {}
    return {
        "executive_summary": str(data.get("executive_summary", "")),
        "topic_summaries": list(data.get("topic_summaries") or []),
        "key_decisions": list(data.get("key_decisions") or []),
        "action_items": list(data.get("action_items") or []),
        "unresolved_questions": list(data.get("unresolved_questions") or []),
        "important_points": list(data.get("important_points") or []),
        "strong_and_weak_arguments": list(data.get("strong_and_weak_arguments") or []),
        "missed_opportunities": list(data.get("missed_opportunities") or []),
        "persuasive_communication_analysis": {
            "argument_structure": str(persuasive.get("argument_structure", "")),
            "logical_consistency": str(persuasive.get("logical_consistency", "")),
            "evidence_support": str(persuasive.get("evidence_support", "")),
            "objection_handling": str(persuasive.get("objection_handling", "")),
            "reasoning_improvements": list(persuasive.get("reasoning_improvements") or []),
            "phrasing_rewrites": list(persuasive.get("phrasing_rewrites") or []),
        },
        "speaker_insights": list(data.get("speaker_insights") or []),
    }
