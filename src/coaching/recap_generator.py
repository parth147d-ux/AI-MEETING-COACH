"""Grounded follow-up email and Slack/Teams recap generators."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def generate_slack_recap(
    summary_data: Dict[str, Any],
    action_items: List[Dict[str, Any]],
    report: Dict[str, Any],
    unresolved_questions: Optional[List[str]] = None,
    balance_and_tone: Optional[Dict[str, Any]] = None,
) -> str:
    """Format a concise Slack/Teams-ready meeting recap grounded in extracted data."""
    score = report.get("overall_score", 0.0)
    grade = report.get("grade", "N/A")
    lines: List[str] = [
        f"*Meeting Recap* — Coaching Score: *{score}/100 (Grade {grade})*",
    ]

    if balance_and_tone and balance_and_tone.get("speaker_count", 0) > 1:
        tone = str(balance_and_tone.get("tone_label", "balanced")).replace("_", " ").title()
        lines.append(
            f"_Talk Balance: {balance_and_tone.get('balance_score', 100.0)}/100 | Tone: {tone}_"
        )

    summary_text = str(summary_data.get("summary", "")).strip()
    if summary_text:
        lines.extend(["", "*Summary*", summary_text])

    decisions = list(summary_data.get("decisions", []) or [])
    if decisions:
        lines.extend(["", "*Decisions*"])
        for dec in decisions[:5]:
            lines.append(f"• {dec}")

    if action_items:
        lines.extend(["", "*Action Items*"])
        for item in action_items[:8]:
            owner = item.get("owner", "Unassigned")
            deadline = item.get("deadline", "Unspecified")
            task = item.get("task", "")
            lines.append(f"• *{owner}* (due: {deadline}): {task}")

    if unresolved_questions:
        lines.extend(["", "*Open Questions*"])
        for q in unresolved_questions[:5]:
            lines.append(f"• {q}")

    return "\n".join(lines).strip() + "\n"


def generate_followup_email(
    summary_data: Dict[str, Any],
    action_items: List[Dict[str, Any]],
    report: Dict[str, Any],
    unresolved_questions: Optional[List[str]] = None,
) -> str:
    """Format a clean follow-up email draft strictly from observed meeting outputs."""
    topics = [str(t).title() for t in (summary_data.get("topics") or [])[:3]]
    subject_topics = " / ".join(topics) if topics else "Recent Meeting"

    lines: List[str] = [
        f"Subject: Follow-up & Action Items — {subject_topics}",
        "",
        "Hi team,",
        "",
        "Thanks for joining the meeting. Here is a quick recap of what we covered and next steps:",
        "",
    ]

    summary_text = str(summary_data.get("summary", "")).strip()
    if summary_text:
        lines.extend(["Summary:", summary_text, ""])

    decisions = list(summary_data.get("decisions", []) or [])
    if decisions:
        lines.append("Key Decisions:")
        for dec in decisions[:6]:
            lines.append(f"- {dec}")
        lines.append("")

    if action_items:
        lines.append("Action Items:")
        for item in action_items[:10]:
            owner = item.get("owner", "Unassigned")
            deadline = item.get("deadline", "Unspecified")
            ts = item.get("timestamp", "")
            prefix = f"[{ts}] " if ts else ""
            lines.append(f"- {prefix}{owner} (due: {deadline}): {item.get('task', '')}")
        lines.append("")

    if unresolved_questions:
        lines.append("Open Questions to Follow Up On:")
        for q in unresolved_questions[:6]:
            lines.append(f"- {q}")
        lines.append("")

    lines.extend(
        [
            f"(Delivery Coaching Score: {report.get('overall_score', 0.0)}/100, Grade {report.get('grade', 'N/A')})",
            "",
            "Please reply if any owner or deadline needs updating.",
        ]
    )
    return "\n".join(lines).strip() + "\n"
