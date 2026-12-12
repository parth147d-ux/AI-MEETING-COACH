"""Stage 1 tests: FFmpeg integration, media probing, WAV skip-conversion, and config."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from src.audio.preprocess import (
    FFmpegMissingError,
    MediaDecodeError,
    extract_audio_to_wav,
    is_whisper_ready_wav,
)
from src.utils.config import get_settings, load_env_file
from src.utils.helpers import find_ffmpeg, get_ffmpeg_status, validate_media_file
from src.video.visual_analysis import analyze_video_file


class TestStage1FFmpegAndConfig(unittest.TestCase):
    def test_skips_conversion_when_already_16k_mono_wav(self) -> None:
        sr = 16000
        tone = (0.2 * np.sin(2 * np.pi * 180.0 * np.linspace(0, 1.0, sr))).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "ready.wav"
            sf.write(str(wav_path), tone, sr, subtype="PCM_16")
            self.assertTrue(is_whisper_ready_wav(wav_path))
            result = extract_audio_to_wav(wav_path, output_wav_path=Path(tmp) / "other.wav")
            # Should return original path directly without writing a duplicate file
            self.assertEqual(result, wav_path)

    def test_resamples_stereo_44k_wav(self) -> None:
        sr = 44100
        t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
        stereo = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 220 * t)], axis=1).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "stereo.wav"
            dest = Path(tmp) / "mono_16k.wav"
            sf.write(str(src), stereo, sr)
            self.assertFalse(is_whisper_ready_wav(src))
            out = extract_audio_to_wav(src, output_wav_path=dest)
            self.assertEqual(out, dest)
            self.assertTrue(is_whisper_ready_wav(out))

    def test_rejects_empty_and_corrupted_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.mp4"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                validate_media_file(empty)

            bad_wav = Path(tmp) / "corrupt.wav"
            bad_wav.write_bytes(b"NOT_A_VALID_RIFF_WAVE_FILE")
            with self.assertRaises((MediaDecodeError, FFmpegMissingError)):
                extract_audio_to_wav(bad_wav)

    def test_ffmpeg_status_shape_and_env_loader(self) -> None:
        status = get_ffmpeg_status()
        self.assertIn("installed", status)
        self.assertIn("install_help", status)
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("TEST_MC_VAR=hello_coach\n", encoding="utf-8")
            os.environ.pop("TEST_MC_VAR", None)
            load_env_file(env_file)
            self.assertEqual(os.environ.get("TEST_MC_VAR"), "hello_coach")
            os.environ.pop("TEST_MC_VAR", None)
        settings = get_settings()
        self.assertGreater(settings.max_upload_mb, 0)

    def test_real_mp3_and_mp4_decoding_with_ffmpeg(self) -> None:
        ffmpeg_exe = find_ffmpeg()
        self.assertIsNotNone(ffmpeg_exe, "Expected FFmpeg to be available via PATH or imageio-ffmpeg")
        assert ffmpeg_exe is not None

        sr = 16000
        t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
        tone = (0.3 * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_wav = tmp_dir / "tone.wav"
            src_img = tmp_dir / "frame.png"
            mp3_path = tmp_dir / "sample.mp3"
            mp4_path = tmp_dir / "sample.mp4"

            sf.write(str(src_wav), tone, sr, subtype="PCM_16")
            Image.new("RGB", (160, 120), color=(90, 140, 200)).save(src_img)

            # Encode real MP3
            p_mp3 = subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(src_wav), "-b:a", "96k", str(mp3_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_mp3.returncode, 0, msg=p_mp3.stderr)

            out_from_mp3 = extract_audio_to_wav(mp3_path, output_wav_path=tmp_dir / "from_mp3.wav")
            self.assertTrue(is_whisper_ready_wav(out_from_mp3))

            # Encode real MP4 (image + audio)
            p_mp4 = subprocess.run(
                [
                    ffmpeg_exe, "-y",
                    "-loop", "1", "-i", str(src_img),
                    "-i", str(src_wav),
                    "-c:v", "libx264", "-t", "1.2", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(mp4_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_mp4.returncode, 0, msg=p_mp4.stderr)

            out_from_mp4 = extract_audio_to_wav(mp4_path, output_wav_path=tmp_dir / "from_mp4.wav")
            self.assertTrue(is_whisper_ready_wav(out_from_mp4))

            vis = analyze_video_file(mp4_path, sample_interval_s=0.5, output_dir=tmp_dir / "frames")
            self.assertTrue(vis["available"])
            self.assertGreaterEqual(vis["frames_analyzed"], 1)


if __name__ == "__main__":
    unittest.main()
