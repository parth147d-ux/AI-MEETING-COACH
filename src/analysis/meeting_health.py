"""Action-item ownership, deadline completeness, and meeting readiness scoring."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.helpers import safe_divide


def evaluate_meeting_health(
    summary_data: Dict[str, Any],
    action_items: List[Dict[str, Any]],
    unresolved_questions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Score meeting follow-through readiness strictly from extracted structured data."""
    open_qs = list(unresolved_questions or [])
    decisions = list(summary_data.get("decisions", []) or [])
    total_actions = len(action_items)

    if total_actions == 0:
        owner_coverage_pct = 0.0
        deadline_coverage_pct = 0.0
        unowned_count = 0
        undated_count = 0
    else:
        owned = sum(
            1
            for item in action_items
            if str(item.get("owner", "")).strip().lower() not in {"", "unassigned"}
        )
        dated = sum(
            1
            for item in action_items
            if str(item.get("deadline", "")).strip().lower() not in {"", "unspecified", "none"}
        )
        unowned_count = total_actions - owned
        undated_count = total_actions - dated
        owner_coverage_pct = round(safe_divide(owned * 100.0, total_actions, 0.0), 1)
        deadline_coverage_pct = round(safe_divide(dated * 100.0, total_actions, 0.0), 1)

    # Weighted readiness score (0-100)
    decision_pts = 25.0 if decisions else 0.0
    if total_actions > 0:
        action_pts = 15.0
        owner_pts = 30.0 * (owner_coverage_pct / 100.0)
        deadline_pts = 20.0 * (deadline_coverage_pct / 100.0)
    else:
        action_pts = 0.0
        owner_pts = 0.0
        deadline_pts = 0.0
    question_pts = 10.0 if len(open_qs) == 0 else max(0.0, 10.0 - len(open_qs) * 3.0)

    readiness_score = round(
        min(100.0, decision_pts + action_pts + owner_pts + deadline_pts + question_pts),
        1,
    )

    if readiness_score >= 75.0:
        status = "actionable"
    elif readiness_score >= 45.0:
        status = "needs_clarity"
    else:
        status = "discussion_only"

    checklist: List[str] = []
    if not decisions:
        checklist.append("Confirm at least one explicit decision or next-step conclusion.")
    if total_actions == 0:
        checklist.append("Capture concrete action items (Who does What by When).")
    else:
        if unowned_count > 0:
            checklist.append(f"Assign a named owner to {unowned_count} unassigned action item(s).")
        if undated_count > 0:
            checklist.append(f"Add target deadlines to {undated_count} undated action item(s).")
    if open_qs:
        checklist.append(f"Follow up on {len(open_qs)} unresolved question(s) in writing.")
    if not checklist:
        checklist.append("All tracked decisions, owners, and deadlines are documented.")

    return {
        "readiness_score": readiness_score,
        "status": status,
        "decision_count": len(decisions),
        "action_item_count": total_actions,
        "owner_coverage_pct": owner_coverage_pct,
        "deadline_coverage_pct": deadline_coverage_pct,
        "unowned_count": unowned_count,
        "undated_count": undated_count,
        "unresolved_question_count": len(open_qs),
        "checklist": checklist,
    }
