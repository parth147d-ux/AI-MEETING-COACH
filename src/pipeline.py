"""Unified multimodal pipeline orchestrator with VRAM hygiene and latency telemetry."""

from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from src.analysis.balance_and_tone import analyze_balance_and_tone
from src.analysis.filler_detection import detect_fillers
from src.analysis.meeting_health import evaluate_meeting_health
from src.analysis.speech_metrics import compute_speech_metrics
from src.audio.cnn_classifier import (
    classify_acoustic_delivery_cnn,
    classify_visual_frames_cnn,
)
from src.audio.diarization import estimate_speaker_turns
from src.audio.features import extract_audio_features
from src.audio.preprocess import extract_audio_to_wav, load_audio, transcribe_audio
from src.coaching.feedback import generate_coaching_report
from src.coaching.llm_coach import generate_llm_coaching
from src.coaching.speaker_coach import evaluate_speakers
from src.nlp.action_items import extract_action_items
from src.nlp.insights_fallback import extract_offline_insights
from src.nlp.summarizer import summarize_meeting
from src.utils.config import get_gemini_api_key, get_settings
from src.utils.helpers import get_device, is_video_file
from src.video.ocr_analysis import extract_slide_text
from src.video.posture_analysis import analyze_posture_and_gaze
from src.video.visual_analysis import (
    analyze_keyframes_with_gemini,
    analyze_keyframes_with_ollama,
    analyze_video_file,
)

ProgressCB = Optional[Callable[[float, str], None]]


def _notify(cb: ProgressCB, pct: float, msg: str) -> None:
    if cb is not None:
        cb(pct, msg)


def compute_file_fingerprint(path: Union[str, Path]) -> str:
    """Compute a fast SHA-256 fingerprint for deduplicating repeat analysis runs."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def analyze_media(
    media_path: Union[str, Path],
    whisper_model: str = "base",
    sample_interval_s: float = 5.0,
    min_speakers: int = 1,
    max_speakers: int = 4,
    prefer_pyannote: bool = True,
    ai_provider: str = "auto",
    ai_model: Optional[str] = None,
    enable_ocr: bool = False,
    enable_mediapipe: bool = False,
    enable_vlm: bool = False,
    prefer_gpu: bool = True,
    slide_image_paths: Optional[Sequence[Union[str, Path]]] = None,
    frames_dir: Optional[Union[str, Path]] = None,
    progress_callback: ProgressCB = None,
) -> Dict[str, Any]:
    """Run the complete multimodal meeting analysis pipeline on a video or audio file."""
    src = Path(media_path)
    settings = get_settings()
    device = get_device(prefer_gpu=prefer_gpu)
    timings_ms: Dict[str, float] = {}

    with tempfile.TemporaryDirectory(prefix="mc_pipe_") as tmp_dir:
        tmp = Path(tmp_dir)

        _notify(progress_callback, 0.08, "Probing & extracting 16 kHz mono audio...")
        t0 = time.perf_counter()
        wav_path = extract_audio_to_wav(
            src,
            output_wav_path=tmp / "audio_16k.wav",
            max_mb=settings.max_upload_mb,
        )
        audio, sr = load_audio(wav_path, sample_rate=16000)
        timings_ms["audio_extract_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        _notify(progress_callback, 0.18, "Extracting acoustic & prosodic DSP features...")
        t0 = time.perf_counter()
        audio_features = extract_audio_features(audio, sr=sr)
        acoustic_cnn = classify_acoustic_delivery_cnn(
            audio, sr=sr, audio_features=audio_features, prefer_gpu=prefer_gpu
        )
        timings_ms["acoustic_dsp_cnn_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        _notify(progress_callback, 0.30, f"Transcribing with Whisper ({whisper_model} on {device.upper()})...")
        t0 = time.perf_counter()
        transcript = transcribe_audio(
            audio, model_size=whisper_model, device=device, unload_model=True
        )
        timings_ms["whisper_asr_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        _notify(progress_callback, 0.50, "Running speaker diarization...")
        t0 = time.perf_counter()
        diarization = estimate_speaker_turns(
            audio,
            sr=sr,
            segments=transcript.get("segments", []),
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            prefer_pyannote=prefer_pyannote,
        )
        transcript["segments"] = diarization["segments"]
        timings_ms["speaker_diarization_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        _notify(progress_callback, 0.62, "Evaluating per-speaker performance...")
        t0 = time.perf_counter()
        speaker_reports = evaluate_speakers(
            diarization["segments"], audio=audio, sr=sr
        )
        timings_ms["speaker_coach_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        visual_analysis: Dict[str, Any] = {"available": False}
        visual_cnn: Dict[str, Any] = {"enabled": False, "dominant_scene": "unavailable"}
        vlm_feedback: Dict[str, Any] = {"enabled": False, "visual_coaching": ""}
        posture_analysis: Dict[str, Any] = {"enabled": False, "status": "skipped", "reason": "Audio-only or disabled."}
        video_frames: List[Dict[str, Any]] = []

        if is_video_file(src):
            _notify(progress_callback, 0.70, "Sampling video keyframes & analyzing visual cues...")
            t0 = time.perf_counter()
            out_frames = Path(frames_dir) if frames_dir else Path("data") / "frames" / src.stem
            visual_analysis = analyze_video_file(
                src,
                sample_interval_s=sample_interval_s,
                output_dir=out_frames,
            )
            video_frames = visual_analysis.get("frames", [])
            if video_frames:
                visual_cnn = classify_visual_frames_cnn(video_frames, prefer_gpu=prefer_gpu)
            timings_ms["visual_analysis_ms"] = round((time.perf_counter() - t0) * 1000, 1)

            if enable_mediapipe and video_frames:
                _notify(progress_callback, 0.76, "Running MediaPipe head/posture/gaze-proxy check...")
                t0 = time.perf_counter()
                posture_analysis = analyze_posture_and_gaze(video_frames, max_frames=8)
                timings_ms["mediapipe_ms"] = round((time.perf_counter() - t0) * 1000, 1)

            if enable_vlm and visual_analysis.get("keyframe_paths"):
                t0 = time.perf_counter()
                if get_gemini_api_key():
                    _notify(progress_callback, 0.80, "Running Gemini Vision keyframe review...")
                    vlm_feedback = analyze_keyframes_with_gemini(
                        visual_analysis["keyframe_paths"],
                        transcript_excerpt=transcript.get("text", ""),
                    )
                    timings_ms["gemini_vision_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                else:
                    _notify(progress_callback, 0.80, "Running local Ollama Vision keyframe review...")
                    vlm_feedback = analyze_keyframes_with_ollama(
                        visual_analysis["keyframe_paths"],
                        transcript_excerpt=transcript.get("text", ""),
                    )
                    timings_ms["ollama_vision_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    return analyze_transcript_bundle(
        transcript=transcript,
        audio_features=audio_features,
        diarization=diarization,
        speaker_reports=speaker_reports,
        visual_analysis=visual_analysis,
        vlm_feedback=vlm_feedback,
        posture_analysis=posture_analysis,
        acoustic_cnn=acoustic_cnn,
        visual_cnn=visual_cnn,
        video_frames=video_frames,
        slide_image_paths=slide_image_paths,
        enable_ocr=enable_ocr,
        prefer_gpu=prefer_gpu,
        ai_provider=ai_provider,
        ai_model=ai_model,
        timings_ms=timings_ms,
        device=device,
        progress_callback=progress_callback,
    )


def analyze_transcript_bundle(
    transcript: Dict[str, Any],
    audio_features: Dict[str, Any],
    diarization: Optional[Dict[str, Any]] = None,
    speaker_reports: Optional[List[Dict[str, Any]]] = None,
    visual_analysis: Optional[Dict[str, Any]] = None,
    vlm_feedback: Optional[Dict[str, Any]] = None,
    posture_analysis: Optional[Dict[str, Any]] = None,
    acoustic_cnn: Optional[Dict[str, Any]] = None,
    visual_cnn: Optional[Dict[str, Any]] = None,
    video_frames: Optional[Sequence[Dict[str, Any]]] = None,
    slide_image_paths: Optional[Sequence[Union[str, Path]]] = None,
    enable_ocr: bool = False,
    prefer_gpu: bool = True,
    ai_provider: str = "auto",
    ai_model: Optional[str] = None,
    timings_ms: Optional[Dict[str, float]] = None,
    device: Optional[str] = None,
    progress_callback: ProgressCB = None,
) -> Dict[str, Any]:
    """Run filler, speech metrics, NLP, OCR topic linking, and AI/rule coaching."""
    timings = dict(timings_ms or {})
    visual = visual_analysis or {"available": False}
    vlm = vlm_feedback or {"enabled": False, "visual_coaching": ""}
    posture = posture_analysis or {"enabled": False, "status": "skipped", "reason": "No video frames."}
    diar = diarization or {
        "speaker_count": len({s.get("speaker", "Speaker 1") for s in transcript.get("segments", [])}) or 1,
        "method": "transcript-labels",
        "segments": transcript.get("segments", []),
        "speaker_stats": [],
        "overlaps": [],
    }
    spk_reports = (
        speaker_reports
        if speaker_reports is not None
        else evaluate_speakers(diar["segments"])
    )

    _notify(progress_callback, 0.84, "Computing speech pace, fillers, summary, and action items...")
    t0 = time.perf_counter()
    filler_stats = detect_fillers(
        transcript.get("text", ""),
        segments=transcript.get("segments", []),
        duration_s=float(audio_features.get("duration_s") or transcript.get("duration") or 0.0),
    )
    speech_metrics = compute_speech_metrics(
        transcript=transcript,
        audio_features=audio_features,
        filler_stats=filler_stats,
    )
    timings["speech_metrics_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    summary_data = summarize_meeting(
        transcript.get("text", ""),
        segments=transcript.get("segments", []),
    )
    action_items = extract_action_items(
        transcript.get("text", ""),
        segments=transcript.get("segments", []),
    )
    offline_insights = extract_offline_insights(diar["segments"])
    balance_and_tone = analyze_balance_and_tone(diar["segments"], spk_reports)
    meeting_health = evaluate_meeting_health(
        summary_data=summary_data,
        action_items=action_items,
        unresolved_questions=offline_insights.get("unresolved_questions", []),
    )
    timings["nlp_extraction_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    ocr_result: Dict[str, Any] = {"enabled": False, "status": "skipped", "slides": [], "reason": "OCR disabled."}
    ocr_inputs: List[Any] = []
    if slide_image_paths:
        ocr_inputs.extend(list(slide_image_paths))
    if enable_ocr and video_frames:
        ocr_inputs.extend(list(video_frames))

    if (enable_ocr or slide_image_paths) and ocr_inputs:
        _notify(progress_callback, 0.88, "Running offline EasyOCR on slides/frames...")
        t0 = time.perf_counter()
        ocr_result = extract_slide_text(
            ocr_inputs,
            topics=summary_data.get("topics", []),
            chapters=summary_data.get("chapters", []),
            prefer_gpu=prefer_gpu,
        )
        timings["easyocr_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    _notify(progress_callback, 0.93, f"Running coaching intelligence ({ai_provider})...")
    t0 = time.perf_counter()
    ai_coaching = generate_llm_coaching(
        segments=diar["segments"],
        speaker_reports=spk_reports,
        provider_name=ai_provider,
        model_name=ai_model,
        ocr_texts=ocr_result.get("slides", []),
    )
    report = generate_coaching_report(
        transcript=transcript,
        audio_features=audio_features,
        filler_stats=filler_stats,
        speech_metrics=speech_metrics,
        summary_data=summary_data,
        action_items=action_items,
        visual_analysis=visual,
        vlm_feedback=vlm,
        llm_coaching=ai_coaching,
        speaker_reports=spk_reports,
    )
    timings["coaching_engine_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    timings["total_ms"] = round(sum(timings.values()), 1)
    _notify(progress_callback, 1.0, "Analysis complete.")

    return {
        "transcript": transcript,
        "audio_features": audio_features,
        "diarization": diar,
        "speaker_reports": spk_reports,
        "filler_stats": filler_stats,
        "speech_metrics": speech_metrics,
        "summary_data": summary_data,
        "action_items": action_items,
        "offline_insights": offline_insights,
        "balance_and_tone": balance_and_tone,
        "meeting_health": meeting_health,
        "visual_analysis": visual,
        "cnn_signals": {
            "acoustic": acoustic_cnn or {"enabled": False, "model_type": "pytorch-1d-cnn"},
            "visual": visual_cnn or {"enabled": False, "model_type": "pytorch-2d-cnn"},
        },
        "ocr_analysis": ocr_result,
        "posture_analysis": posture,
        "ai_coaching": ai_coaching,
        "report": report,
        "telemetry": {
            "device": device or get_device(prefer_gpu=prefer_gpu),
            "timings_ms": timings,
        },
    }
