"""Rule-based diagnostic evaluation for meeting delivery, structure, and visuals."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def evaluate_coaching_rules(
    speech_metrics: Dict[str, Any],
    filler_stats: Dict[str, Any],
    audio_features: Dict[str, Any],
    summary_data: Dict[str, Any],
    action_items: List[Dict[str, Any]],
    visual_analysis: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Evaluate all meeting signals and return structured coaching findings.

    Each finding includes:
      - category
      - severity: 'strength' | 'improve' | 'critical'
      - observation: metric-backed finding
      - what_to_do: clear target behavior
      - how_to_do_it: practical, step-by-step technique
    """
    findings: List[Dict[str, str]] = []
    word_count = int(speech_metrics.get("word_count", 0))
    if word_count == 0:
        findings.append(
            {
                "category": "Audio & Speech",
                "severity": "critical",
                "observation": "No intelligible speech was transcribed from the recording.",
                "what_to_do": "Verify microphone input and audio track before analyzing.",
                "how_to_do_it": (
                    "Check that the meeting recording is not muted, test with a short "
                    "10-second clip, and ensure the speaker is close enough to the mic."
                ),
            }
        )
        return findings

    # 1. Speaking Pace
    wpm = float(speech_metrics.get("wpm", 0.0))
    if 110 <= wpm <= 160:
        findings.append(
            {
                "category": "Speaking Pace",
                "severity": "strength",
                "observation": f"Your speaking pace is {wpm} WPM, which is in the ideal 110-160 WPM conversational range.",
                "what_to_do": "Maintain this steady cadence while varying speed slightly for emphasis.",
                "how_to_do_it": "Slow down ~15% on key takeaways or numbers so listeners can absorb them.",
            }
        )
    elif wpm > 160:
        sev = "critical" if wpm > 185 else "improve"
        findings.append(
            {
                "category": "Speaking Pace",
                "severity": sev,
                "observation": f"Your speaking pace is {wpm} WPM, which is faster than the 110-160 WPM target.",
                "what_to_do": "Slow down your delivery and insert deliberate 1-second pauses after key points.",
                "how_to_do_it": (
                    "At the end of every 2-3 sentences, close your mouth, take a silent breath, "
                    "and count 'one' mentally before starting the next idea."
                ),
            }
        )
    else:
        findings.append(
            {
                "category": "Speaking Pace",
                "severity": "improve",
                "observation": f"Your speaking pace is {wpm} WPM, which may feel slow or hesitant to listeners.",
                "what_to_do": "Pick up your baseline energy and tighten transitions between thoughts.",
                "how_to_do_it": (
                    "Outline 3 bullet points before speaking so you don't search for words mid-sentence."
                ),
            }
        )

    # 2. Filler Words
    strict_rate = float(filler_stats.get("strict_fillers_per_min", 0.0))
    strict_count = int(filler_stats.get("strict_filler_count", 0))
    top_fillers = list(filler_stats.get("strict_breakdown", {}).items())[:3]
    top_str = ", ".join(f"'{k}' ({v}x)" for k, v in top_fillers) if top_fillers else "none"

    if strict_rate <= 1.5:
        findings.append(
            {
                "category": "Clarity & Fillers",
                "severity": "strength",
                "observation": f"Low filler usage: {strict_count} strict fillers ({strict_rate}/min).",
                "what_to_do": "Keep replacing hesitation sounds with clean silence.",
                "how_to_do_it": "Continue pausing silently when transitioning between topics.",
            }
        )
    else:
        sev = "critical" if strict_rate >= 4.0 else "improve"
        findings.append(
            {
                "category": "Clarity & Fillers",
                "severity": sev,
                "observation": f"Detected {strict_count} strict fillers ({strict_rate}/min). Most frequent: {top_str}.",
                "what_to_do": "Replace filler words with a silent 0.5-second pause.",
                "how_to_do_it": (
                    "Practice the 'Pause-Instead-of-Filler' drill: whenever you feel 'um' or 'you know' "
                    "coming, press your lips together for half a second. Silence sounds confident; fillers dilute authority."
                ),
            }
        )

    # 3. Vocal Expressiveness & Energy
    pitch_std = float(audio_features.get("pitch_std_hz", 0.0))
    dyn_range = float(audio_features.get("dynamic_range_db", 0.0))
    exp_score = float(audio_features.get("expressiveness_score", 0.0))

    if exp_score >= 60.0:
        findings.append(
            {
                "category": "Vocal Expression",
                "severity": "strength",
                "observation": f"Strong vocal expressiveness (score {exp_score}/100, pitch variation {pitch_std} Hz, dynamic range {dyn_range} dB).",
                "what_to_do": "Keep using vocal contrast to highlight priorities.",
                "how_to_do_it": "Pair upward inflection for questions with firm downward inflection on decisions.",
            }
        )
    else:
        findings.append(
            {
                "category": "Vocal Expression",
                "severity": "improve",
                "observation": f"Vocal delivery is relatively flat (expressiveness {exp_score}/100, pitch std {pitch_std} Hz).",
                "what_to_do": "Add pitch and volume contrast so key points stand out.",
                "how_to_do_it": (
                    "In each explanation, emphasize 1-2 anchor words per sentence by speaking them "
                    "slightly louder and slower, and sit/stand upright to support breath."
                ),
            }
        )

    # 4. Pauses & Speech Ratio
    speech_ratio = float(audio_features.get("speech_ratio", 0.75))
    long_pauses = int(audio_features.get("long_pause_count", 0))
    if speech_ratio > 0.90:
        findings.append(
            {
                "category": "Pauses & Breathing Room",
                "severity": "improve",
                "observation": f"Very dense speech ({round(speech_ratio * 100)}% active speaking) with minimal breathing room.",
                "what_to_do": "Leave space for others to process and chime in.",
                "how_to_do_it": "After finishing a point or asking a question, wait a full 3 seconds before speaking again.",
            }
        )
    elif long_pauses >= 5 and speech_ratio < 0.50:
        findings.append(
            {
                "category": "Pauses & Breathing Room",
                "severity": "improve",
                "observation": f"Frequent long silences ({long_pauses} pauses >= 1.5s; {round(speech_ratio * 100)}% speech ratio).",
                "what_to_do": "Tighten transitions or acknowledge pauses explicitly if thinking/sharing screens.",
                "how_to_do_it": "Say 'Let me pull that up — one moment' rather than leaving dead air.",
            }
        )
    else:
        findings.append(
            {
                "category": "Pauses & Breathing Room",
                "severity": "strength",
                "observation": f"Balanced speech-to-pause ratio ({round(speech_ratio * 100)}% active speech).",
                "what_to_do": "Keep this natural conversational rhythm.",
                "how_to_do_it": "Use intentional 1-second pauses right before announcing a decision.",
            }
        )

    # 5. Meeting Structure, Engagement & Actionability
    questions = int(speech_metrics.get("question_count", 0))
    decisions = summary_data.get("decisions", [])
    if questions == 0 and word_count > 80:
        findings.append(
            {
                "category": "Engagement & Teaching",
                "severity": "improve",
                "observation": "No questions were detected in the transcript.",
                "what_to_do": "Check for understanding instead of delivering a one-way monologue.",
                "how_to_do_it": (
                    "Every 3-5 minutes, ask an open check-in question like 'What edge cases do you see here?' "
                    "or 'Does this timeline work for everyone?'"
                ),
            }
        )
    elif questions >= 2:
        findings.append(
            {
                "category": "Engagement & Teaching",
                "severity": "strength",
                "observation": f"Interactive delivery with {questions} questions asked.",
                "what_to_do": "Keep inviting input and confirming alignment.",
                "how_to_do_it": "Follow up open questions by summarizing the group's answer.",
            }
        )

    if len(action_items) == 0 and word_count > 60:
        findings.append(
            {
                "category": "Actionability",
                "severity": "improve",
                "observation": "No clear action items with owners/deadlines were detected.",
                "what_to_do": "End every meeting segment with explicit next steps: Who does What by When.",
                "how_to_do_it": (
                    "Use the formula: '[Name] will [deliverable] by [day/time]' and repeat it "
                    "in the final 60 seconds of the meeting."
                ),
            }
        )
    elif len(action_items) > 0:
        unassigned = sum(1 for item in action_items if item.get("owner") == "Unassigned")
        if unassigned > 0:
            findings.append(
                {
                    "category": "Actionability",
                    "severity": "improve",
                    "observation": f"Found {len(action_items)} action items, but {unassigned} lack a named owner.",
                    "what_to_do": "Assign a single owner and target date to every task.",
                    "how_to_do_it": "Avoid saying 'we should do X'; instead ask 'Who owns X by Friday?'",
                }
            )
        else:
            findings.append(
                {
                    "category": "Actionability",
                    "severity": "strength",
                    "observation": f"Clear ownership on {len(action_items)} action item(s) and {len(decisions)} decision(s).",
                    "what_to_do": "Send a brief written recap immediately after the call.",
                    "how_to_do_it": "Paste the extracted action items into your team chat with owners tagged.",
                }
            )

    # 6. Visual Presence (only if video frames were actually analyzed)
    if visual_analysis and visual_analysis.get("available"):
        lighting = visual_analysis.get("lighting_status", "good")
        vis_score = float(visual_analysis.get("visual_engagement_score", 0.0))
        if lighting == "good" and vis_score >= 60:
            findings.append(
                {
                    "category": "Visual Presence",
                    "severity": "strength",
                    "observation": f"Good lighting and visual clarity (score {vis_score}/100, {visual_analysis.get('frames_analyzed', 0)} frames sampled).",
                    "what_to_do": "Maintain camera framing and clean visual transitions.",
                    "how_to_do_it": "Keep your primary light source in front of you and camera at eye level.",
                }
            )
        else:
            notes = " ".join(visual_analysis.get("notes", [])) or f"Visual score {vis_score}/100."
            findings.append(
                {
                    "category": "Visual Presence",
                    "severity": "improve",
                    "observation": notes,
                    "what_to_do": "Improve lighting, camera focus, or visual pacing.",
                    "how_to_do_it": (
                        "Place a soft light facing you (avoid sitting with a bright window behind you), "
                        "and if presenting slides, advance or annotate visuals every 60-90 seconds."
                    ),
                }
            )

    return findings
