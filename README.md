<div align="center">

# AI Meeting Coach — Multimodal Delivery & Executive Coaching Engine

**FFmpeg-backed audio/video ingestion, Whisper ASR, speaker diarization & per-speaker coaching, interchangeable Gemini/Ollama 10-point AI intelligence, and offline EasyOCR + MediaPipe visual communication analysis.**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1%2BCUDA-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Whisper](https://img.shields.io/badge/OpenAI%20Whisper-ASR-412991?style=flat)
![Librosa](https://img.shields.io/badge/Librosa-Acoustic%20DSP-1F77B4?style=flat)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Diarization%20%26%20NLP-F7931E?style=flat&logo=scikitlearn&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://ai-meeting-coach-hohoho.streamlit.app/)
[![CI](https://github.com/parth147d-ux/AI-MEETING-COACH/actions/workflows/ci.yml/badge.svg)](https://github.com/parth147d-ux/AI-MEETING-COACH/actions/workflows/ci.yml)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Unittest-26%20Passed-2EA44F?style=flat)

**Live Deployment:** [https://ai-meeting-coach-hohoho.streamlit.app/](https://ai-meeting-coach-hohoho.streamlit.app/)

</div>

---

## Architecture & Highlights

- **Stage 1 — Smart FFmpeg Ingestion (`src/audio/preprocess.py`, `src/utils/helpers.py`)**: Auto-detects `ffmpeg` and `ffprobe` (`FFMPEG_BINARY`, `PATH`, `imageio_ffmpeg`, WinGet/Chocolatey/Scoop paths), validates containers/streams before decoding, skips unnecessary conversion for already-ready 16 kHz mono WAV files, and provides native `soundfile`/`librosa` fallback for `.wav`/`.flac`/`.ogg`.
- **Stage 2 — Dual-Backend Speaker Diarization & Per-Speaker Coach (`src/audio/diarization.py`, `src/coaching/speaker_coach.py`)**: Uses `pyannote/speaker-diarization-3.1` when installed with `HF_TOKEN`, or offline MFCC + delta + $F_0$ pitch + spectral clustering (`min_speakers`/`max_speakers`, single-speaker fast-path, overlap/shift detection). Labels speakers consistently (`Speaker 1`, `Speaker 2`, ...) without inventing real names and generates individual speaker performance cards.
- **Stage 3 — Interchangeable LLM Coaching (`src/llm/provider.py`, `src/coaching/llm_coach.py`)**: Seamlessly switches between **Google Gemini API** (reading `GEMINI_API_KEY` strictly from `.env`/environment with HTTP 429 exponential-backoff retries) and **Local Ollama** (3B–4B quantized models like `qwen2.5:3b` for offline execution), producing a grounded 10-point coaching schema that separates observed transcript evidence from AI interpretation.
- **Stage 4 — Offline Slide OCR & Posture/Gaze-Proxy Analysis (`src/video/ocr_analysis.py`, `src/video/posture_analysis.py`)**: Deduplicates frames before running local **EasyOCR** on slides/screenshots and links extracted text to meeting topics via TF-IDF; runs **MediaPipe** FaceMesh & Pose on evenly subsampled frames with explainable confidence scores and non-judgmental disclaimers.
- **6 GB VRAM Hardware Optimization (`src/pipeline.py`)**: Explicitly unloads Whisper (`del model; torch.cuda.empty_cache(); gc.collect()`) before running downstream GPU/CPU stages, with automatic CUDA-to-CPU fallback on OOM.
- **Offline CNN Fallbacks, Readiness Scoring & Shareable Exports**:
  - `src/audio/cnn_classifier.py` — Lightweight PyTorch 1D/2D CNN acoustic delivery & visual scene classifiers when external LLMs are unavailable.
  - `src/nlp/insights_fallback.py` — Zero-LLM unresolved question, key-point, and argument cue extraction with `[MM:SS]` citations.
  - `src/analysis/balance_and_tone.py` & `src/analysis/meeting_health.py` — Speaking-time balance score, collaborative vs. directive tone ratio, and follow-through readiness checklist.
  - `src/coaching/recap_generator.py` & `src/utils/exporters.py` — Grounded Slack/Teams recaps, follow-up email drafts, and `.srt` / `.vtt` / `.txt` / `.csv` / `.md` / `.json` exports.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Stage 1: FFmpeg Ingestion & Validation"]
        MediaInput["Video / Audio / Slide Images / Transcript"] --> Probe["ffprobe & Size/Codec Validation"]
        Probe --> WavCheck{"Already 16kHz Mono WAV?"}
        WavCheck -->|Yes| Waveform["16kHz Float32 Waveform"]
        WavCheck -->|No| FFmpegExtract["FFmpeg / soundfile Audio Extraction"]
        FFmpegExtract --> Waveform
        MediaInput --> FrameSampler["Keyframe Sampler (ffmpeg / torchvision.io)"]
    end

    subgraph DiarizationDSP["Stage 2: Listen & Speaker Diarization"]
        Waveform --> WhisperASR["Whisper ASR (FP16 CUDA -> Unload VRAM)"]
        Waveform --> AcousticDSP["Acoustic DSP (YIN Pitch, RMS dB, Pauses)"]
        Waveform --> Diarizer["pyannote.audio or MFCC+Pitch Clustering"]
        WhisperASR --> Diarizer
        Diarizer --> SpeakerCoach["Per-Speaker Performance Reports"]
    end

    subgraph VisionOCR["Stage 4: Offline Visual & Slide Analysis"]
        FrameSampler --> FrameMetrics["Lighting, Sharpness & Scene Change"]
        FrameSampler --> EasyOCR["Optional EasyOCR (Deduplicated Frames)"]
        FrameSampler --> MediaPipe["Optional MediaPipe (Subsampled Pose & Gaze Proxy)"]
    end

    subgraph Intelligence["Stage 3: Configurable AI Coaching"]
        Diarizer --> RuleNLP["TF-IDF Chapters, Fillers, Action Items & Rewrites"]
        EasyOCR --> TopicLink["TF-IDF Slide-to-Topic Association"]
        TopicLink --> LLMRouter["LLM Provider Router (auto / gemini / ollama / off)"]
        SpeakerCoach --> LLMRouter
        LLMRouter --> GeminiAPI["Gemini API (.env GEMINI_API_KEY)"]
        LLMRouter --> OllamaLocal["Local Ollama (qwen2.5:3b / llama3.2:3b)"]
        RuleNLP --> Dashboard["Streamlit 7-Tab UI & CLI (.md / .json)"]
        GeminiAPI --> Dashboard
        OllamaLocal --> Dashboard
        MediaPipe --> Dashboard
    end
```

---

## Setup Instructions

### 1. Python Environment
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. FFmpeg Installation on Windows (Required for MP4 / MP3 / M4A)
Option A — WinGet (Recommended):
```powershell
winget install Gyan.FFmpeg
```
Restart PowerShell after installing so `ffmpeg` and `ffprobe` are on `PATH`.

Option B — Bundled Python binary (if you don't have admin/WinGet):
```powershell
pip install imageio-ffmpeg
```
Or point `FFMPEG_BINARY=C:\path\to\ffmpeg.exe` inside `.env`.

### 3. Option A: Gemini API Configuration
1. Open `.env` (copied from `.env.example`).
2. Set:
```env
AI_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```
`GEMINI_API_KEY` is read strictly on the Python backend and is never exposed in frontend code.

### 4. Option B: Local Offline LLM with Ollama (3B–4B Recommended for 6 GB VRAM)
1. Install Ollama for Windows from https://ollama.com/download.
2. Pull a quantized 3B–4B model suited for RTX 3050 (6 GB VRAM) / 16 GB RAM:
```powershell
ollama pull qwen3:4b
# optional local vision for keyframes: ollama pull gemma3:4b
```
3. Set in `.env`:
```env
AI_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b
```

### 5. Optional Offline OCR & Visual Pose Dependencies
If you want local slide OCR and MediaPipe head/posture cues (keep your existing CUDA PyTorch wheel intact):
```powershell
pip install mediapipe
pip install easyocr --no-deps
pip install opencv-python-headless scipy python-bidi PyYAML ninja
```

---

## Running the Application & Tests

```powershell
# Run all 26 automated tests
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# Launch Streamlit dashboard
.\venv\Scripts\streamlit.exe run app.py

# Run headless CLI report generator
.\venv\Scripts\python.exe cli.py path\to\meeting.wav --ai-provider auto --out-dir data\reports
```

### Docker Deployment
```bash
cp .env.example .env
docker compose up --build -d
# App runs on http://localhost:8501
```

---

## Truthful Status: Implemented Features, Setup-Dependent Features & Known Limitations

### Implemented & Verified
- Smart FFmpeg probing, 16 kHz mono WAV skip-conversion, stereo resampling, corrupted/empty file errors.
- Whisper transcription with CUDA/CPU selection, OOM CPU fallback, and explicit VRAM cleanup.
- Acoustic DSP (`librosa` YIN pitch, RMS dB dynamics, pause counts) & strict vs. discourse filler detection.
- Speaker diarization with `min_speakers`/`max_speakers`, single-speaker fast-path, `pyannote.audio` integration, offline MFCC+pitch clustering fallback, and individual speaker performance cards.
- Interchangeable `GeminiProvider` (429 retry/error handling) and `OllamaProvider` (local `/api/tags` + `/api/chat`) generating 10-point grounded coaching JSON.
- Offline `EasyOCR` deduplicated slide text extraction + topic matching, and `MediaPipe` subsampled frame posture/gaze-proxy observations with explainable confidence scores and non-judgmental disclaimers.
- 7-tab Streamlit dashboard + SHA-256 session caching + `.md`/`.json` downloads + headless `cli.py` + bundled `imageio-ffmpeg` (`9.0.2`) + live `easyocr` (`1.7.2`) + `mediapipe` (`1.4.0` Tasks) + local Ollama `qwen3:4b` & `gemma3:4b` Vision + 26 passing unit/integration tests.

### Requires Additional Local Setup Only If Using Optional Cloud / Gated Backends
- **Gemini API** (`GEMINI_API_KEY` in `.env`) if you prefer cloud Gemini over local Ollama `qwen3:4b` / `gemma3:4b`.
- **`pyannote.audio` + `HF_TOKEN`** if you want neural x-vector diarization instead of the built-in offline MFCC + pitch clustering.

### Known Limitations
- Without `pyannote.audio` + `HF_TOKEN`, offline MFCC+pitch clustering may merge speakers who share similar microphone acoustics or speak in very short bursts.
- Simultaneous overlapping speech cannot be separated into two clean transcripts without dedicated source separation; the pipeline flags suspected mid-segment shifts/overlaps instead.
- MediaPipe computes approximate geometric head/shoulder proxies on sampled frames; it cannot measure psychological confidence, honesty, or attention.
