"""Coaching report synthesis ('teach, express, and coach') and Markdown export."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.coaching.rewriter import generate_delivery_rewrites
from src.coaching.rules import evaluate_coaching_rules


def generate_coaching_report(
    transcript: Dict[str, Any],
    audio_features: Dict[str, Any],
    filler_stats: Dict[str, Any],
    speech_metrics: Dict[str, Any],
    summary_data: Dict[str, Any],
    action_items: List[Dict[str, Any]],
    visual_analysis: Optional[Dict[str, Any]] = None,
    vlm_feedback: Optional[Dict[str, Any]] = None,
    llm_coaching: Optional[Dict[str, Any]] = None,
    speaker_reports: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Combine all multimodal signals into an actionable coaching report."""
    findings = evaluate_coaching_rules(
        speech_metrics=speech_metrics,
        filler_stats=filler_stats,
        audio_features=audio_features,
        summary_data=summary_data,
        action_items=action_items,
        visual_analysis=visual_analysis,
    )

    strengths = [f for f in findings if f["severity"] == "strength"]
    improvements = [f for f in findings if f["severity"] in {"improve", "critical"}]
    # Sort critical items first
    improvements.sort(key=lambda x: 0 if x["severity"] == "critical" else 1)

    clarity = float(speech_metrics.get("clarity_score", 0.0))
    expressiveness = float(audio_features.get("expressiveness_score", 0.0))
    structure_bonus = min(100.0, 50.0 + len(action_items) * 12.0 + len(summary_data.get("decisions", [])) * 10.0)

    if visual_analysis and visual_analysis.get("available"):
        vis_score = float(visual_analysis.get("visual_engagement_score", 0.0))
        overall_score = round(
            0.40 * clarity + 0.25 * expressiveness + 0.20 * structure_bonus + 0.15 * vis_score,
            1,
        )
    else:
        overall_score = round(
            0.48 * clarity + 0.30 * expressiveness + 0.22 * structure_bonus,
            1,
        )

    if int(speech_metrics.get("word_count", 0)) == 0:
        overall_score = 0.0

    grade = _score_to_grade(overall_score)
    executive_coaching = _build_executive_narrative(
        overall_score=overall_score,
        grade=grade,
        speech_metrics=speech_metrics,
        filler_stats=filler_stats,
        strengths=strengths,
        improvements=improvements,
    )

    playbook = [
        f"**{item['category']}** — {item['what_to_do']} *How:* {item['how_to_do_it']}"
        for item in improvements[:4]
    ]
    if not playbook:
        playbook = [
            "Keep your current pace and clarity; focus on summarizing decisions and action owners at the end of every meeting."
        ]

    rewrites = generate_delivery_rewrites(transcript.get("segments", []))

    return {
        "overall_score": overall_score,
        "grade": grade,
        "scores": {
            "clarity": clarity,
            "expressiveness": expressiveness,
            "structure": round(structure_bonus, 1),
            "visual": (
                float(visual_analysis.get("visual_engagement_score", 0.0))
                if visual_analysis and visual_analysis.get("available")
                else None
            ),
        },
        "executive_coaching": executive_coaching,
        "strengths": strengths,
        "improvements": improvements,
        "rewrites": rewrites,
        "next_meeting_playbook": playbook,
        "speaker_reports": speaker_reports or [],
        "vlm_feedback": vlm_feedback or {"enabled": False, "visual_coaching": ""},
        "llm_coaching": llm_coaching or {"enabled": False, "analysis": {}},
    }


def _score_to_grade(score: float) -> str:
    if score >= 85:
        return "A"
    if score >= 72:
        return "B"
    if score >= 58:
        return "C"
    return "D"


def _build_executive_narrative(
    overall_score: float,
    grade: str,
    speech_metrics: Dict[str, Any],
    filler_stats: Dict[str, Any],
    strengths: List[Dict[str, str]],
    improvements: List[Dict[str, str]],
) -> str:
    wpm = speech_metrics.get("wpm", 0)
    fillers = filler_stats.get("strict_filler_count", 0)
    word_count = speech_metrics.get("word_count", 0)
    if word_count == 0:
        return "No speech was detected in this recording, so delivery coaching could not be generated."

    top_strength = strengths[0]["observation"] if strengths else "You completed the recording and maintained steady focus."
    top_fix = (
        f"{improvements[0]['category']}: {improvements[0]['what_to_do']}"
        if improvements
        else "Maintain your current delivery habits and continue ending with clear action owners."
    )

    return (
        f"Overall Meeting Coaching Score: **{overall_score}/100 (Grade {grade})** across "
        f"{word_count} spoken words at **{wpm} WPM** with **{fillers} strict filler(s)**. "
        f"**What worked:** {top_strength} "
        f"**Highest-leverage improvement:** {top_fix}"
    )


def format_coaching_markdown(
    report: Dict[str, Any],
    summary_data: Dict[str, Any],
    action_items: List[Dict[str, Any]],
) -> str:
    """Render the complete coaching report as downloadable Markdown."""
    lines: List[str] = [
        "# AI Meeting Coach Report",
        "",
        f"**Overall Score:** {report['overall_score']}/100 (Grade {report['grade']})",
        "",
        "## Executive Coaching",
        report["executive_coaching"],
        "",
        "## Meeting Summary",
        summary_data.get("summary", ""),
        "",
    ]

    topics = summary_data.get("topics", [])
    if topics:
        lines.append(f"**Key Topics:** {', '.join(topics)}")
        lines.append("")

    if action_items:
        lines.append("## Action Items")
        for item in action_items:
            lines.append(
                f"- [{item['timestamp']}] **{item['owner']}** ({item['priority']}, due: {item['deadline']}): {item['task']}"
            )
        lines.append("")

    lines.append("## What To Do & How To Do It (Next Meeting Playbook)")
    for idx, step in enumerate(report.get("next_meeting_playbook", []), start=1):
        lines.append(f"{idx}. {step}")
    lines.append("")

    speaker_reports = report.get("speaker_reports", [])
    if speaker_reports:
        lines.append("## Individual Speaker Performance")
        for spk in speaker_reports:
            lines.append(
                f"- **{spk['speaker']}**: {spk['duration_s']}s ({spk['talk_share_pct']}% share), "
                f"{spk['wpm']} WPM, {spk['strict_filler_count']} strict fillers, "
                f"Clarity {spk['clarity_score']}/100, Questions: {spk['questions_asked']}"
            )
        lines.append("")

    llm = report.get("llm_coaching", {})
    if llm.get("enabled") and llm.get("analysis"):
        ai = llm["analysis"]
        lines.append(f"## AI Coaching Intelligence ({llm.get('provider', 'llm')})")
        if ai.get("executive_summary"):
            lines.append(ai["executive_summary"])
            lines.append("")
        if ai.get("unresolved_questions"):
            lines.append("### Unresolved Questions")
            for q in ai["unresolved_questions"]:
                lines.append(f"- {q}")
            lines.append("")

    vlm = report.get("vlm_feedback", {})
    if vlm.get("enabled") and vlm.get("visual_coaching"):
        lines.append("## Multimodal Visual Coaching (Gemini Vision)")
        lines.append(vlm["visual_coaching"])
        lines.append("")

    return "\n".join(lines)
