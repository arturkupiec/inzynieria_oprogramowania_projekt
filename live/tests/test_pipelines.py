"""Tests for live anonymization adapters (+25% margin, pixelation+noise, audio, FFmpeg)."""

from __future__ import annotations

import math

import numpy as np

from live.ffmpeg_io import build_decoder_input_args, build_encoder_output_args
from live.pipelines import (
    LIVE_MASK_MARGIN_PCT,
    LiveAudioAdapter,
    LiveVideoAdapter,
    expand_box_with_margin,
    generate_beep_1khz_minus20dbfs,
    pixelate_with_noise,
    solid_fill_mask,
)


def test_live_margin_expansion_25_percent() -> None:
    assert LIVE_MASK_MARGIN_PCT == 0.25
    x, y, w, h = expand_box_with_margin(100, 100, 80, 40, frame_w=1920, frame_h=1080)
    # dx = 20, dy = 10 -> x=80, y=90, w=120, h=60
    assert (x, y, w, h) == (80, 90, 120, 60)

    # Clamped at frame edges
    cx, cy, cw, ch = expand_box_with_margin(5, 5, 40, 40, frame_w=60, frame_h=60)
    assert cx == 0 and cy == 0 and cw <= 60 and ch <= 60


def test_pixelate_with_noise_is_blocky_and_irreversible() -> None:
    rng_img = np.random.default_rng(42)
    orig = rng_img.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    masked = orig.copy()
    pixelate_with_noise(masked, 20, 20, 128, 128, rng=np.random.default_rng(7))

    # Outside region untouched
    assert np.array_equal(orig[:20, :], masked[:20, :])
    # Inside region modified into constant >=16x16 blocks (NOT Gaussian blur)
    block = max(16, 128 // 8)
    assert block == 16
    cell = masked[20 : 20 + block, 20 : 20 + block]
    assert np.all(cell == cell[0, 0])
    assert not np.array_equal(orig[20:148, 20:148], masked[20:148, 20:148])


def test_solid_fill_mask_opaque() -> None:
    frame = np.full((100, 200, 3), 255, dtype=np.uint8)
    solid_fill_mask(frame, 10, 10, 50, 20)
    roi = frame[10:30, 10:60]
    assert np.all(roi == np.array([18, 22, 30], dtype=np.uint8))


def test_beep_1khz_minus20dbfs_and_audio_adapter_preserves_length() -> None:
    sr = 16000
    beep = generate_beep_1khz_minus20dbfs(sr, sample_rate=sr)
    assert beep.shape == (sr,)
    assert abs(float(np.max(np.abs(beep))) - 0.1) < 0.005

    # Dominant frequency must be 1000 Hz
    freqs = np.fft.rfftfreq(sr, d=1.0 / sr)
    peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(beep))))])
    assert abs(peak_hz - 1000.0) <= 2.0

    # Audio adapter preserves exact byte length while modulating voice
    adapter = LiveAudioAdapter(scope_voice=True, sample_rate=sr)
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    voice = (0.4 * np.sin(2.0 * math.pi * 220.0 * t) * 32767.0).astype(np.int16).tobytes()
    out_bytes, _ = adapter.process_pcm16(voice)
    assert len(out_bytes) == len(voice)
    assert out_bytes != voice


def test_video_adapter_initializes_with_live_margin() -> None:
    adapter = LiveVideoAdapter(fps=30.0, scope_face=True, scope_txt=True, margin_pct=0.25)
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    out, stats = adapter.process_frame(frame)
    assert out.shape == frame.shape
    assert set(stats.keys()) == {"faces", "plates", "texts"}


def test_ffmpeg_args_strip_metadata_and_use_cpu_fallback() -> None:
    dec = build_decoder_input_args("rtsp://mediamtx:8554/in/cam1", device="cpu")
    assert "-rtsp_transport" in dec and "tcp" in dec
    assert "-hwaccel" not in dec

    enc = build_encoder_output_args(30.0, "rtsp://mediamtx:8554/live/t1", device="cpu")
    assert "libx264" in enc
    assert "aac" in enc
    assert "-map_metadata" in enc and "-1" in enc
    assert enc[-1] == "rtsp://mediamtx:8554/live/t1"
