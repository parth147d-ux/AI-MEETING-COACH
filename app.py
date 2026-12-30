"""Streamlit UI for AI Meeting Coach — Multimodal Delivery & Executive Coaching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from src.coaching.feedback import format_coaching_markdown
from src.coaching.recap_generator import generate_followup_email, generate_slack_recap
from src.llm.provider import OllamaProvider
from src.pipeline import (
    analyze_media,
    analyze_transcript_bundle,
    compute_file_fingerprint,
)
from src.utils.config import get_settings
from src.utils.exporters import (
    export_segments_to_srt,
    export_segments_to_txt,
    export_segments_to_vtt,
)
from src.utils.helpers import (
    format_timestamp,
    get_device,
    get_ffmpeg_status,
    save_uploaded_file,
)
from src.video.ocr_analysis import is_easyocr_available
from src.video.posture_analysis import is_mediapipe_available

st.set_page_config(
    page_title="AI Meeting Coach",
    page_icon="🎙️",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=20, show_spinner=False)
def _cached_ffmpeg_status() -> Dict[str, Any]:
    return get_ffmpeg_status()


@st.cache_data(ttl=15, show_spinner=False)
def _cached_ollama_models(base_url: str) -> List[str]:
    return OllamaProvider(base_url=base_url).list_local_models()


@st.cache_data(ttl=15, show_spinner=False)
def _cached_ollama_vision_model(base_url: str) -> str | None:
    return OllamaProvider(base_url=base_url).find_vision_model()


settings = get_settings()
ffmpeg_status = _cached_ffmpeg_status()

st.title("🎙️ AI Meeting Coach")
st.caption(
    "Listen & see meeting recordings: Whisper ASR, speaker diarization, acoustic DSP, "
    "Gemini/Ollama coaching, offline EasyOCR & MediaPipe visual cues."
)

if "analysis_cache" not in st.session_state:
    st.session_state["analysis_cache"] = {}

# ---------------------------------------------------------------------------
# Processing Settings (Sidebar)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Processing Settings")

    cuda_available = get_device(prefer_gpu=True) == "cuda"
    prefer_gpu = st.checkbox(
        "Use CUDA GPU Acceleration",
        value=cuda_available,
        disabled=not cuda_available,
        help="Automatically falls back to CPU if CUDA is unavailable or VRAM is tight.",
    )
    active_device = get_device(prefer_gpu=prefer_gpu)
    st.info(f"Active Compute: **{active_device.upper()}**")

    if ffmpeg_status["installed"]:
        st.success(f"FFmpeg: Ready ({ffmpeg_status.get('version') or 'detected'})")
    else:
        st.warning("FFmpeg not found on PATH (.wav/.flac/.ogg work natively).")
        with st.expander("How to install FFmpeg on Windows"):
            st.code(ffmpeg_status["install_help"], language="powershell")

    experience_mode = st.radio(
        "Experience Mode",
        options=["Guided Coach", "Pro Analytics"],
        index=0,
    )

    st.subheader("Transcription & Diarization")
    whisper_model = st.selectbox(
        "Whisper Model",
        options=["tiny", "base", "small", "medium"],
        index=1,
        help="'base' or 'small' fits a 6GB VRAM GPU comfortably in FP16.",
    )
    col_min, col_max = st.columns(2)
    min_speakers = col_min.number_input("Min Speakers", min_value=1, max_value=8, value=1)
    max_speakers = col_max.number_input("Max Speakers", min_value=1, max_value=10, value=4)
    if max_speakers < min_speakers:
        max_speakers = min_speakers
    prefer_pyannote = st.checkbox(
        "Use pyannote.audio when HF_TOKEN is set",
        value=True,
        help="Falls back automatically to offline MFCC + pitch clustering when unavailable.",
    )

    st.subheader("AI Coaching Provider")
    ai_provider = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "ollama", "off"],
        index=["auto", "gemini", "ollama", "off"].index(
            settings.ai_provider if settings.ai_provider in {"auto", "gemini", "ollama", "off"} else "auto"
        ),
        help="Credentials are read strictly from environment / .env (never stored in frontend).",
    )
    st.caption(
        f"GEMINI_API_KEY (.env): {'✅ Configured' if settings.has_gemini_key else '❌ Not set'}"
    )

    ai_model: str | None = None
    if ai_provider == "gemini":
        ai_model = st.text_input("Gemini Model", value=settings.gemini_model)
    elif ai_provider in {"ollama", "auto"}:
        local_models = _cached_ollama_models(settings.ollama_base_url)
        if local_models:
            st.caption(f"Ollama local models: {', '.join(local_models[:5])}")
            default_idx = local_models.index(settings.ollama_model) if settings.ollama_model in local_models else 0
            ai_model = st.selectbox("Ollama Model", options=local_models, index=default_idx)
        else:
            ai_model = st.text_input(
                "Ollama Model (3B–4B recommended)",
                value=settings.ollama_model,
                help="Start Ollama and run `ollama pull qwen2.5:3b` for offline LLM coaching.",
            )

    st.subheader("Visual & Offline OCR")
    sample_interval_s = st.slider("Frame Sample Interval (sec)", min_value=2, max_value=30, value=5)
    enable_ocr = st.checkbox(
        f"Offline Slide OCR (EasyOCR {'✅' if is_easyocr_available() else '⚠️ not installed'})",
        value=is_easyocr_available(),
    )
    enable_mediapipe = st.checkbox(
        f"Offline Posture & Eye-Contact (MediaPipe {'✅' if is_mediapipe_available() else '⚠️ not installed'})",
        value=is_mediapipe_available(),
    )
    ollama_vision_model = _cached_ollama_vision_model(settings.ollama_base_url)
    has_vlm = settings.has_gemini_key or bool(ollama_vision_model)
    vlm_label = (
        "Multimodal Vision on Keyframes (Gemini)"
        if settings.has_gemini_key
        else (
            f"Local Vision on Keyframes ({ollama_vision_model})"
            if ollama_vision_model
            else "Multimodal Vision (needs .env Gemini key or Ollama vision model)"
        )
    )
    enable_vlm = st.checkbox(
        vlm_label,
        value=bool(ollama_vision_model and not settings.has_gemini_key),
        disabled=not has_vlm,
    )

    if st.button("Clear Cached Analyses"):
        st.session_state["analysis_cache"] = {}
        st.session_state.pop("last_results", None)
        st.session_state.pop("last_media_path", None)
        st.rerun()


# ---------------------------------------------------------------------------
# Input Tabs
# ---------------------------------------------------------------------------
input_tab1, input_tab2 = st.tabs(["📁 Upload Meeting Media & Slides", "📝 Analyze Transcript Text"])

results: Dict[str, Any] | None = None

with input_tab1:
    c_media, c_slides = st.columns([2, 1])
    uploaded = c_media.file_uploader(
        f"Upload Meeting Video or Audio (max {settings.max_upload_mb} MB)",
        type=["mp4", "mkv", "mov", "webm", "avi", "wav", "mp3", "m4a", "flac", "ogg"],
    )
    uploaded_slides = c_slides.file_uploader(
        "Optional: Upload Slides / Screenshots (OCR)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )

    if uploaded is not None:
        if st.button("Analyze Recording", type="primary"):
            progress_bar = st.progress(0.0, text="Validating uploaded files...")
            try:
                saved_path = save_uploaded_file(
                    uploaded,
                    Path("data") / "uploads",
                    max_mb=settings.max_upload_mb,
                )
                slide_paths: List[Path] = []
                for s_file in uploaded_slides or []:
                    slide_paths.append(
                        save_uploaded_file(s_file, Path("data") / "slides", max_mb=25)
                    )

                file_hash = compute_file_fingerprint(saved_path)
                slides_key = ",".join(p.name for p in slide_paths)
                cache_key = (
                    f"{file_hash}|{whisper_model}|{min_speakers}-{max_speakers}|"
                    f"{prefer_pyannote}|{ai_provider}|{ai_model}|{sample_interval_s}|"
                    f"{enable_ocr}|{enable_mediapipe}|{enable_vlm}|{prefer_gpu}|{slides_key}"
                )

                if cache_key in st.session_state["analysis_cache"]:
                    results = st.session_state["analysis_cache"][cache_key]
                    progress_bar.progress(1.0, text="Loaded cached analysis results.")
                else:
                    def _on_progress(pct: float, msg: str) -> None:
                        progress_bar.progress(min(1.0, max(0.0, pct)), text=msg)

                    results = analyze_media(
                        saved_path,
                        whisper_model=whisper_model,
                        sample_interval_s=float(sample_interval_s),
                        min_speakers=int(min_speakers),
                        max_speakers=int(max_speakers),
                        prefer_pyannote=prefer_pyannote,
                        ai_provider=ai_provider,
                        ai_model=ai_model,
                        enable_ocr=enable_ocr,
                        enable_mediapipe=enable_mediapipe,
                        enable_vlm=enable_vlm,
                        prefer_gpu=prefer_gpu,
                        slide_image_paths=slide_paths or None,
                        progress_callback=_on_progress,
                    )
                    st.session_state["analysis_cache"][cache_key] = results

                st.session_state["last_results"] = results
                st.session_state["last_media_path"] = str(saved_path)
                st.success("Meeting analysis completed.")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Analysis failed: {exc}")

with input_tab2:
    sample_text = (
        "Speaker 1: Hi everyone, um, today we need to finalize the Q3 product launch timeline.\n"
        "Speaker 2: Good point. What latency target are we committing to before Friday?\n"
        "Speaker 1: Basically, the backend API is averaging 120ms, and I will complete staging tests by Friday.\n"
        "Speaker 2: Makes sense. Maybe we should also review the rollout checklist tomorrow morning?"
    )
    raw_text = st.text_area("Paste meeting transcript", value=sample_text, height=150)
    col_dur, col_s = st.columns(2)
    est_duration_min = col_dur.number_input(
        "Estimated duration (minutes)",
        min_value=0.2,
        max_value=180.0,
        value=0.8,
        step=0.25,
    )
    text_slides = col_s.file_uploader(
        "Optional: Slide images for OCR",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="text_slides_uploader",
    )

    if st.button("Analyze Transcript"):
        if not raw_text.strip():
            st.error("Please enter transcript text before analyzing.")
        else:
            slide_paths = [
                save_uploaded_file(sf_item, Path("data") / "slides", max_mb=25)
                for sf_item in (text_slides or [])
            ]
            duration_s = float(est_duration_min) * 60.0
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            if len(lines) == 1:
                lines = [p.strip() + "." for p in raw_text.split(".") if p.strip()]
            seg_dur = duration_s / max(1, len(lines))
            segments = []
            for idx, ln in enumerate(lines):
                spk = "Speaker 1"
                txt = ln
                if ":" in ln and ln.split(":", 1)[0].lower().startswith("speaker"):
                    spk, txt = ln.split(":", 1)
                    spk = spk.strip().title()
                    txt = txt.strip()
                segments.append(
                    {
                        "id": idx,
                        "start": round(idx * seg_dur, 2),
                        "end": round((idx + 1) * seg_dur, 2),
                        "timestamp": format_timestamp(idx * seg_dur),
                        "speaker": spk,
                        "text": txt,
                    }
                )
            full_clean = " ".join(s["text"] for s in segments)
            txt_hash = hashlib.sha256(full_clean.encode("utf-8")).hexdigest()[:12]
            cache_key = f"txt|{txt_hash}|{est_duration_min}|{ai_provider}|{ai_model}|{len(slide_paths)}"

            if cache_key in st.session_state["analysis_cache"]:
                results = st.session_state["analysis_cache"][cache_key]
            else:
                with st.spinner("Running NLP, speaker metrics, and AI coaching..."):
                    results = analyze_transcript_bundle(
                        transcript={
                            "text": full_clean,
                            "language": "en",
                            "duration": duration_s,
                            "segments": segments,
                        },
                        audio_features={
                            "duration_s": duration_s,
                            "speech_duration_s": duration_s * 0.82,
                            "speech_ratio": 0.82,
                            "pause_count": 1,
                            "long_pause_count": 0,
                            "pitch_std_hz": 0.0,
                            "dynamic_range_db": 0.0,
                            "expressiveness_score": 50.0,
                        },
                        slide_image_paths=slide_paths or None,
                        enable_ocr=bool(slide_paths),
                        prefer_gpu=prefer_gpu,
                        ai_provider=ai_provider,
                        ai_model=ai_model,
                    )
                    st.session_state["analysis_cache"][cache_key] = results
            st.session_state["last_results"] = results

if results is None:
    results = st.session_state.get("last_results")

# ---------------------------------------------------------------------------
# Results Dashboard
# ---------------------------------------------------------------------------
if results:
    report = results["report"]
    summary_data = results["summary_data"]
    action_items = results["action_items"]
    speech_metrics = results["speech_metrics"]
    filler_stats = results["filler_stats"]
    audio_features = results["audio_features"]
    diarization = results.get("diarization", {})
    speaker_reports = results.get("speaker_reports", [])
    visual_analysis = results["visual_analysis"]
    ocr_analysis = results.get("ocr_analysis", {})
    posture_analysis = results.get("posture_analysis", {})
    ai_coaching = results.get("ai_coaching", {})
    ai_data = ai_coaching.get("analysis", {}) if ai_coaching.get("enabled") else {}
    offline_insights = results.get("offline_insights", {})
    transcript = results["transcript"]
    telemetry = results.get("telemetry", {})

    st.divider()
    (
        tab_overview,
        tab_transcript,
        tab_speakers,
        tab_ai_summary,
        tab_actions,
        tab_coaching,
        tab_visual,
    ) = st.tabs(
        [
            "🎯 Meeting Overview",
            "📜 Transcript",
            "🗣️ Speaker Analysis",
            "🧠 AI Summary",
            "✅ Action Items",
            "✍️ Communication Coaching",
            "👁️ Visual Analysis",
        ]
    )

    # 1. Meeting Overview
    with tab_overview:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Overall Score", f"{report['overall_score']}/100", f"Grade {report['grade']}")
        c2.metric("Clarity", f"{report['scores']['clarity']}/100")
        c3.metric("Expressiveness", f"{report['scores']['expressiveness']}/100")
        c4.metric("Speakers", f"{diarization.get('speaker_count', 1)}", diarization.get("method", ""))
        vis_val = report["scores"]["visual"]
        c5.metric("Visual", f"{vis_val}/100" if vis_val is not None else "N/A")

        st.subheader("Executive Coaching Overview")
        st.markdown(report["executive_coaching"])

        media_file_str = st.session_state.get("last_media_path")
        if media_file_str and Path(media_file_str).is_file():
            media_p = Path(media_file_str)
            with st.expander("🎬 Recorded Media Playback", expanded=False):
                if media_p.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}:
                    st.video(str(media_p))
                else:
                    st.audio(str(media_p))

        if ai_coaching.get("enabled"):
            st.success(f"AI Coaching active via **{ai_coaching.get('provider')}** (`{ai_coaching.get('model')}`).")
        else:
            cnn_ac = results.get("cnn_signals", {}).get("acoustic", {})
            cnn_note = (
                f" | PyTorch 1D-CNN Acoustic Style: `{cnn_ac.get('delivery_style')}` (conf {cnn_ac.get('confidence')})"
                if cnn_ac.get("enabled")
                else ""
            )
            st.info(
                f"Offline CNN + deterministic coaching active ({ai_coaching.get('reason', 'AI provider off')}{cnn_note})."
            )

        mh = results.get("meeting_health", {})
        if mh:
            with st.expander(
                f"📋 Follow-Through Readiness: {mh.get('readiness_score', 0.0)}/100 ({str(mh.get('status', '')).replace('_', ' ').title()})",
                expanded=False,
            ):
                h1, h2, h3, h4 = st.columns(4)
                h1.metric("Decisions", mh.get("decision_count", 0))
                h2.metric("Owner Coverage", f"{mh.get('owner_coverage_pct', 0.0)}%")
                h3.metric("Deadline Coverage", f"{mh.get('deadline_coverage_pct', 0.0)}%")
                h4.metric("Open Questions", mh.get("unresolved_question_count", 0))
                for step in mh.get("checklist", []):
                    st.markdown(f"- {step}")

        col_s, col_p = st.columns(2)
        with col_s:
            st.subheader("Observed Strengths")
            for item in report["strengths"]:
                with st.expander(f"🟢 {item['category']}", expanded=False):
                    st.write(f"**Observation:** {item['observation']}")
                    st.write(f"**Keep doing:** {item['how_to_do_it']}")

        with col_p:
            st.subheader("Next Meeting Playbook")
            for idx, step in enumerate(report.get("next_meeting_playbook", []), start=1):
                st.markdown(f"{idx}. {step}")

        dl1, dl2 = st.columns(2)
        md_report = format_coaching_markdown(report, summary_data, action_items)
        dl1.download_button(
            "⬇️ Download Coaching Report (.md)",
            data=md_report,
            file_name="meeting_coaching_report.md",
            mime="text/markdown",
        )
        dl2.download_button(
            "⬇️ Download Full Audit (.json)",
            data=json.dumps(results, indent=2, default=str),
            file_name="meeting_audit_report.json",
            mime="application/json",
        )

        open_qs = ai_data.get("unresolved_questions") or offline_insights.get("unresolved_questions", [])
        with st.expander("📤 Shareable Slack Recap & Follow-Up Email Draft"):
            rc1, rc2 = st.tabs(["Slack / Teams", "Follow-Up Email"])
            slack_text = generate_slack_recap(
                summary_data,
                action_items,
                report,
                unresolved_questions=open_qs,
                balance_and_tone=results.get("balance_and_tone"),
            )
            email_text = generate_followup_email(
                summary_data,
                action_items,
                report,
                unresolved_questions=open_qs,
            )
            rc1.text_area("Copy-ready Slack / Teams Recap", value=slack_text, height=220)
            rc2.text_area("Copy-ready Follow-Up Email", value=email_text, height=260)

    # 2. Interactive Transcript
    with tab_transcript:
        st.subheader("Interactive Speaker Transcript")
        segs = transcript.get("segments", [])
        speaker_opts = ["All Speakers"] + sorted({str(s.get("speaker", "Speaker 1")) for s in segs})
        f1, f2 = st.columns([1, 2])
        sel_speaker = f1.selectbox("Filter by Speaker", options=speaker_opts)
        search_q = f2.text_input("Search transcript keywords", value="").strip().lower()

        filtered = [
            s
            for s in segs
            if (sel_speaker == "All Speakers" or s.get("speaker", "Speaker 1") == sel_speaker)
            and (not search_q or search_q in str(s.get("text", "")).lower())
        ]
        st.caption(f"Showing {len(filtered)} of {len(segs)} segments.")
        for seg in filtered:
            ts = format_timestamp(float(seg.get("start", 0.0)))
            spk = seg.get("speaker", "Speaker 1")
            st.markdown(f"**[{ts}] `{spk}`:** {seg.get('text', '')}")

        with st.expander("Raw Full Transcript"):
            st.write(transcript.get("text", ""))

        if segs:
            ex1, ex2, ex3 = st.columns(3)
            ex1.download_button(
                "⬇️ Download Subtitles (.srt)",
                data=export_segments_to_srt(segs),
                file_name="meeting_transcript.srt",
                mime="text/plain",
            )
            ex2.download_button(
                "⬇️ Download WebVTT (.vtt)",
                data=export_segments_to_vtt(segs),
                file_name="meeting_transcript.vtt",
                mime="text/vtt",
            )
            ex3.download_button(
                "⬇️ Download Transcript (.txt)",
                data=export_segments_to_txt(segs),
                file_name="meeting_transcript.txt",
                mime="text/plain",
            )

    # 3. Speaker Analysis
    with tab_speakers:
        st.subheader("Speaker Diarization & Participation")
        bt = results.get("balance_and_tone", {})
        if bt:
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Talk Balance", f"{bt.get('balance_score', 100.0)}/100")
            b2.metric("Meeting Tone", str(bt.get("tone_label", "neutral")).replace("_", " ").title())
            b3.metric("Collaborative Cues", bt.get("collaborative_cue_count", 0))
            b4.metric("Directive Cues", bt.get("directive_cue_count", 0))
            st.caption(bt.get("balance_note", ""))
        if speaker_reports:
            df_spk = pd.DataFrame(speaker_reports)
            ch_col1, ch_col2 = st.columns(2)
            with ch_col1:
                bar_share = (
                    alt.Chart(df_spk)
                    .mark_bar()
                    .encode(
                        x=alt.X("speaker:N", title="Speaker"),
                        y=alt.Y("talk_share_pct:Q", title="Talk Share (%)"),
                        color="speaker:N",
                        tooltip=["speaker", "duration_s", "talk_share_pct", "turns", "wpm"],
                    )
                    .properties(title="Speaking-Time Distribution (%)", height=260)
                )
                st.altair_chart(bar_share, width="stretch")
            with ch_col2:
                bar_wpm = (
                    alt.Chart(df_spk)
                    .mark_bar()
                    .encode(
                        x=alt.X("speaker:N", title="Speaker"),
                        y=alt.Y("wpm:Q", title="Speaking Pace (WPM)"),
                        color="speaker:N",
                        tooltip=["speaker", "wpm", "strict_filler_count", "clarity_score"],
                    )
                    .properties(title="Speaking Pace by Speaker (WPM)", height=260)
                )
                st.altair_chart(bar_wpm, width="stretch")

            st.subheader("Individual Speaker Performance Cards")
            ai_speaker_map = {
                str(ins.get("speaker", "")): ins
                for ins in ai_data.get("speaker_insights", [])
                if ins.get("speaker")
            }
            for rep in speaker_reports:
                with st.expander(
                    f"🗣️ {rep['speaker']} — {rep['talk_share_pct']}% talk time | {rep['wpm']} WPM | Clarity {rep['clarity_score']}/100",
                    expanded=True,
                ):
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Speaking Time", f"{rep['duration_s']}s", f"{rep['turns']} turns")
                    m2.metric("Pace", f"{rep['wpm']} WPM")
                    m3.metric("Strict Fillers", rep["strict_filler_count"], f"{rep['strict_fillers_per_min']}/min")
                    m4.metric("Questions Asked", rep["questions_asked"])
                    m5.metric("Listening Cues", rep["listening_acknowledgements"])

                    if rep.get("observed_strengths"):
                        st.markdown("**Observed Strengths:** " + " · ".join(rep["observed_strengths"]))
                    if rep.get("coaching_recommendations"):
                        st.markdown("**Coaching Recommendations:**")
                        for rec in rep["coaching_recommendations"]:
                            st.markdown(f"- {rec}")
                    ai_ins = ai_speaker_map.get(rep["speaker"])
                    if ai_ins:
                        st.info(
                            f"**AI Contribution Analysis (Interpretation):** {ai_ins.get('ai_interpretation', '')} "
                            f"**Next Step:** {ai_ins.get('recommended_next_step', '')}"
                        )
                    st.caption(rep["disclaimer"])

        overlaps = diarization.get("overlaps", [])
        if overlaps:
            st.subheader("Potential Overlapping Speech / Mid-Segment Shifts")
            st.dataframe(pd.DataFrame(overlaps), width="stretch")

        seg_paces = speech_metrics.get("segment_paces", [])
        if len(seg_paces) > 1:
            st.subheader("Speaking Pace Timeline (WPM)")
            df_pace = pd.DataFrame(seg_paces)
            line = (
                alt.Chart(df_pace)
                .mark_line(point=True)
                .encode(
                    x=alt.X("timestamp:N", title="Timestamp", sort=None),
                    y=alt.Y("wpm:Q", title="WPM"),
                    tooltip=["timestamp", "wpm", "words", "text"],
                )
                .properties(height=240)
            )
            st.altair_chart(line, width="stretch")

        if experience_mode == "Pro Analytics":
            st.subheader("Pro Acoustic DSP Telemetry")
            st.json(audio_features)

    # 4. AI Summary & Argument Intelligence
    with tab_ai_summary:
        st.subheader("Executive Meeting Summary")
        if ai_data.get("executive_summary"):
            st.write(ai_data["executive_summary"])
        else:
            st.write(summary_data.get("summary", ""))

        topics = summary_data.get("topics", [])
        if topics:
            st.write("**Key Topics:** " + " · ".join(f"`{t}`" for t in topics))

        if ai_data.get("topic_summaries"):
            st.subheader("Topic-Wise Discussion Summary (AI)")
            for ts_item in ai_data["topic_summaries"]:
                st.markdown(
                    f"- **[{ts_item.get('timestamp', '')}] {ts_item.get('topic', 'Topic')}:** {ts_item.get('summary', '')}"
                )
        elif summary_data.get("chapters"):
            st.subheader("Topic Timeline Chapters (Offline TF-IDF)")
            st.dataframe(
                pd.DataFrame(summary_data["chapters"])[["timestamp", "title", "preview"]],
                width="stretch",
            )

        c_dec, c_unres = st.columns(2)
        with c_dec:
            st.subheader("Key Decisions & Conclusions")
            decisions = ai_data.get("key_decisions") or summary_data.get("decisions", [])
            if decisions:
                for d in decisions:
                    st.markdown(f"- {d}")
            else:
                st.info("No explicit decisions detected.")

        with c_unres:
            st.subheader("Unresolved Questions")
            unres = ai_data.get("unresolved_questions") or offline_insights.get("unresolved_questions", [])
            if unres:
                if not ai_data.get("unresolved_questions"):
                    st.caption("Offline heuristic fallback (connect Gemini or Ollama for deep reasoning).")
                for q in unres:
                    st.markdown(f"- {q}")
            else:
                st.info("No unresolved questions detected.")

        imp_pts = ai_data.get("important_points") or offline_insights.get("important_points", [])
        if imp_pts:
            st.subheader("Important Discussion Points")
            if not ai_data.get("important_points"):
                st.caption("Offline heuristic fallback based on metrics, decisions, and risk cues.")
            for pt in imp_pts:
                st.markdown(f"- {pt}")

        args_list = ai_data.get("strong_and_weak_arguments") or offline_insights.get("strong_and_weak_arguments", [])
        if args_list:
            st.subheader("Strong & Weak Arguments (Observed Evidence vs. Interpretation)")
            if not ai_data.get("strong_and_weak_arguments"):
                st.caption("Offline heuristic fallback separating concrete metrics from hedged claims.")
            for arg in args_list:
                tag = "💪 Strong" if str(arg.get("quality", "")).lower() == "strong" else "⚠️ Weak"
                with st.container(border=True):
                    st.markdown(f"**{tag} — {arg.get('speaker', 'Speaker')}**")
                    st.write(f"**Observed Evidence:** {arg.get('observed_evidence', '')}")
                    st.write(f"**AI Interpretation:** {arg.get('ai_interpretation', '')}")

    # 5. Action Items
    with tab_actions:
        st.subheader("Action Items")
        ai_actions = ai_data.get("action_items", [])
        if ai_actions:
            st.markdown("**AI-Extracted Commitments (Traceable to Transcript)**")
            st.dataframe(pd.DataFrame(ai_actions), width="stretch")
        st.markdown("**Rule-Based Action Items**")
        if action_items:
            df_actions = pd.DataFrame(action_items)
            st.dataframe(df_actions, width="stretch")
            st.download_button(
                "⬇️ Export Action Items (.csv)",
                data=df_actions.to_csv(index=False),
                file_name="meeting_action_items.csv",
                mime="text/csv",
            )
        else:
            st.info("No explicit action items detected.")

    # 6. Communication Coaching
    with tab_coaching:
        st.subheader("Communication & Persuasion Coaching")
        pers = ai_data.get("persuasive_communication_analysis", {})
        if pers and any(pers.get(k) for k in ("argument_structure", "logical_consistency", "evidence_support", "objection_handling")):
            p1, p2 = st.columns(2)
            p1.info(f"**Argument Structure:** {pers.get('argument_structure', '')}")
            p1.info(f"**Evidence Support:** {pers.get('evidence_support', '')}")
            p2.info(f"**Logical Consistency:** {pers.get('logical_consistency', '')}")
            p2.info(f"**Objection Handling:** {pers.get('objection_handling', '')}")

            if pers.get("reasoning_improvements"):
                st.markdown("**Reasoning Improvements:**")
                for tip in pers["reasoning_improvements"]:
                    st.markdown(f"- {tip}")

        if ai_data.get("missed_opportunities"):
            st.subheader("Missed Communication Opportunities")
            for opp in ai_data["missed_opportunities"]:
                st.markdown(f"- {opp}")

        all_rewrites = (pers.get("phrasing_rewrites") or []) + report.get("rewrites", [])
        if all_rewrites:
            st.subheader("✍️ Stronger Phrasing Rewrites (Before → Say Instead)")
            for rw in all_rewrites[:6]:
                with st.container(border=True):
                    st.caption(f"[{rw.get('timestamp', '00:00')}] {rw.get('why', '')}")
                    col_b, col_a = st.columns(2)
                    col_b.markdown(f"**Before:** {rw.get('before', '')}")
                    col_a.markdown(f"**Say instead:** {rw.get('after', '')}")

        st.subheader("Diagnostic Delivery Coaching (What to Do & How to Do It)")
        for item in report["improvements"]:
            badge = "🔴" if item["severity"] == "critical" else "🟡"
            with st.expander(f"{badge} {item['category']}", expanded=True):
                st.write(f"**Observed:** {item['observation']}")
                st.write(f"**What to do:** {item['what_to_do']}")
                st.write(f"**How to do it:** {item['how_to_do_it']}")

        if ai_data.get("speaker_insights"):
            st.subheader("AI Speaker-by-Speaker Communication Insights")
            for ins in ai_data["speaker_insights"]:
                with st.container(border=True):
                    st.markdown(f"**{ins.get('speaker', 'Speaker')}**")
                    st.write(f"**Observed Behaviour:** {ins.get('observed_behaviour', '')}")
                    st.write(f"**AI Interpretation:** {ins.get('ai_interpretation', '')}")
                    st.write(f"**Recommended Next Step:** {ins.get('recommended_next_step', '')}")

    # 7. Visual Analysis (Frames, EasyOCR, MediaPipe, VLM, Telemetry)
    with tab_visual:
        if visual_analysis.get("available"):
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("Frames Sampled", visual_analysis["frames_analyzed"])
            v2.metric("Lighting", visual_analysis["lighting_status"])
            v3.metric("Avg Sharpness", visual_analysis["avg_sharpness"])
            v4.metric("Visual Score", f"{visual_analysis['visual_engagement_score']}/100")
            for note in visual_analysis.get("notes", []):
                st.warning(note)
        else:
            st.info("Video frame telemetry not run (audio-only/transcript input or no video frames extracted).")

        st.subheader("📄 Offline Slide & Frame OCR (EasyOCR)")
        if ocr_analysis.get("enabled"):
            slides = ocr_analysis.get("slides", [])
            if slides:
                for sl in slides:
                    with st.expander(
                        f"[{sl['timestamp']}] Confidence {sl['confidence']} | Topics: {', '.join(sl['related_topics']) or 'General'}",
                        expanded=True,
                    ):
                        st.write(sl["text"])
            else:
                st.info("EasyOCR scanned frames/slides and found no readable text blocks.")
        else:
            st.info(ocr_analysis.get("reason", "EasyOCR not run."))

        st.subheader("🧍 Offline Posture & Approximate Eye-Contact (MediaPipe)")
        if posture_analysis.get("enabled"):
            mp1, mp2, mp3, mp4 = st.columns(4)
            mp1.metric("Frames Checked", posture_analysis["frames_processed"])
            mp2.metric("Approx. Camera-Facing", f"{posture_analysis['approx_camera_facing_pct']}%")
            mp3.metric("Approx. Level Posture", f"{posture_analysis['approx_level_posture_pct']}%")
            mp4.metric("Confidence Score", posture_analysis["confidence_score"])
            st.caption(posture_analysis.get("confidence_explanation", ""))
            st.warning(posture_analysis.get("disclaimer", ""))
            if experience_mode == "Pro Analytics" and posture_analysis.get("frame_observations"):
                st.dataframe(pd.DataFrame(posture_analysis["frame_observations"]), width="stretch")
        else:
            st.info(posture_analysis.get("reason", "MediaPipe not run."))

        vlm = report.get("vlm_feedback", {})
        if vlm.get("enabled") and vlm.get("visual_coaching"):
            st.subheader(f"Multimodal Visual Coaching ({vlm.get('model', 'VLM')})")
            st.markdown(vlm["visual_coaching"])

        kf_paths = [p for p in visual_analysis.get("keyframe_paths", []) if Path(p).exists()]
        if kf_paths:
            st.subheader("Sampled Keyframes")
            cols = st.columns(min(4, len(kf_paths)))
            for idx, kf in enumerate(kf_paths):
                cols[idx % len(cols)].image(kf, width="stretch")

        with st.expander("Pipeline Latency, CNN Signals & Hardware Telemetry"):
            st.json({"telemetry": telemetry, "cnn_signals": results.get("cnn_signals", {})})
