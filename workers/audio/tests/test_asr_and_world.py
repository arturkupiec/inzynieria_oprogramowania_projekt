"""Unit tests for AsrTranscriber (CUDA->CPU fallback, mixed PL/EN word timestamps) and pyworld WORLD vocoder path."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from audio_worker.asr import AsrTranscriber, _select_device_and_compute
from audio_worker.modulation import (
    ModulationParams,
    _modulate_with_pyworld,
    _warp_spectral_envelope,
)


def test_asr_device_and_compute_type_selection() -> None:
    assert _select_device_and_compute("cuda", None) == ("cuda", "float16")
    assert _select_device_and_compute("cpu", None) == ("cpu", "int8")
    assert _select_device_and_compute("mps", None) == ("cpu", "int8")


def test_asr_cuda_fallback_to_cpu_and_mixed_pl_en_word_timestamps(
    tmp_path: Path, monkeypatch: Any
) -> None:
    calls: list[tuple[str, str]] = []

    @dataclass
    class _W:
        word: str
        start: float
        end: float
        probability: float = 0.98

    @dataclass
    class _Seg:
        text: str
        start: float
        end: float
        language: str
        words: list[_W]

    @dataclass
    class _Info:
        language: str
        all_language_probs: list[tuple[str, float]]

    class _FakeWhisperModel:
        def __init__(self, model_size: str, **kwargs: Any) -> None:
            dev = kwargs["device"]
            ct = kwargs["compute_type"]
            calls.append((dev, ct))
            if dev == "cuda":
                raise RuntimeError("CUDA driver unavailable")

        def transcribe(self, audio: np.ndarray, *, multilingual: bool = False, **kwargs: Any) -> tuple[list[_Seg], _Info]:
            assert kwargs.get("word_timestamps") is True
            assert multilingual is True
            segs = [
                _Seg(
                    text="Dzień dobry nazywam się Jan Kowalski",
                    start=0.0,
                    end=1.8,
                    language="pl",
                    words=[
                        _W("Dzień", 0.0, 0.3),
                        _W("dobry", 0.32, 0.6),
                        _W("nazywam", 0.65, 1.0),
                        _W("się", 1.02, 1.15),
                        _W("Jan", 1.2, 1.45),
                        _W("Kowalski", 1.48, 1.8),
                    ],
                ),
                _Seg(
                    text="My name is John Smith",
                    start=2.0,
                    end=3.4,
                    language="en",
                    words=[
                        _W("My", 2.0, 2.2),
                        _W("name", 2.22, 2.5),
                        _W("is", 2.52, 2.7),
                        _W("John", 2.72, 3.0),
                        _W("Smith", 3.02, 3.4),
                    ],
                ),
            ]
            return segs, _Info(language="pl", all_language_probs=[("pl", 0.6), ("en", 0.4)])

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

    asr = AsrTranscriber(
        model_size_or_path="medium",
        device="cuda",
        download_root=tmp_path / "whisper_cache",
        local_files_only=True,
    )
    sr = 16000
    t = np.arange(sr * 4, dtype=np.float32) / sr
    signal = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)

    segments = asr.transcribe(signal, sample_rate=sr)

    # First tried cuda/float16, then automatically fell back to cpu/int8
    assert calls == [("cuda", "float16"), ("cpu", "int8")]
    assert asr.device == "cpu"
    assert asr.compute_type == "int8"

    # Mixed PL and EN segments preserved with exact ms word timestamps
    assert len(segments) == 2
    assert segments[0].language == "pl"
    assert segments[1].language == "en"
    assert segments[0].words[-1].word == "Kowalski"
    assert segments[0].words[-1].start_ms == 1480
    assert segments[0].words[-1].end_ms == 1800
    assert segments[1].words[-1].word == "Smith"
    assert segments[1].words[-1].start_ms == 3020
    assert segments[1].words[-1].end_ms == 3400


def test_warp_spectral_envelope_and_pyworld_invocation(monkeypatch: Any) -> None:
    # 1. Verify spectral envelope warping shifts formant peak upward/downward accurately
    n_frames, n_bins = 20, 257
    sp = np.full((n_frames, n_bins), 1e-4, dtype=np.float64)
    # Place formant peak at bin 40
    sp[:, 40] = 10.0

    sp_up = _warp_spectral_envelope(sp, formant_factor=1.25)
    assert sp_up.shape == sp.shape
    assert np.all(np.isfinite(sp_up)) and np.all(sp_up > 0.0)
    peak_up = int(np.argmax(sp_up[0]))
    assert abs(peak_up - 50) <= 1  # 40 * 1.25 = 50

    sp_down = _warp_spectral_envelope(sp, formant_factor=0.8)
    peak_down = int(np.argmax(sp_down[0]))
    assert abs(peak_down - 32) <= 1  # 40 * 0.80 = 32

    # 2. Verify _modulate_with_pyworld calls dio -> stonemask -> cheaptrick -> d4c -> synthesize
    captured: dict[str, Any] = {}
    fake_pw = types.ModuleType("pyworld")

    def _dio(x: np.ndarray, fs: int, frame_period: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        n_f = int(len(x) / (fs * frame_period / 1000.0)) + 1
        f0 = np.full(n_f, 150.0, dtype=np.float64)
        f0[:3] = 0.0  # Unvoiced frames MUST remain 0.0
        t_axis = np.arange(n_f, dtype=np.float64) * (frame_period / 1000.0)
        return f0, t_axis

    def _stonemask(x: np.ndarray, f0: np.ndarray, t: np.ndarray, fs: int) -> np.ndarray:
        return f0.copy()

    def _cheaptrick(x: np.ndarray, f0: np.ndarray, t: np.ndarray, fs: int) -> np.ndarray:
        out = np.full((len(f0), 257), 1e-3, dtype=np.float64)
        out[:, 40] = 5.0
        return out

    def _d4c(x: np.ndarray, f0: np.ndarray, t: np.ndarray, fs: int) -> np.ndarray:
        return np.full((len(f0), 257), 0.1, dtype=np.float64)

    def _synthesize(
        f0: np.ndarray, sp_in: np.ndarray, ap_in: np.ndarray, fs: int, frame_period: float = 5.0
    ) -> np.ndarray:
        captured["f0"] = f0.copy()
        captured["sp"] = sp_in.copy()
        captured["ap"] = ap_in.copy()
        return np.zeros(int(len(f0) * fs * frame_period / 1000.0), dtype=np.float64)

    fake_pw.dio = _dio  # type: ignore[attr-defined]
    fake_pw.stonemask = _stonemask  # type: ignore[attr-defined]
    fake_pw.cheaptrick = _cheaptrick  # type: ignore[attr-defined]
    fake_pw.d4c = _d4c  # type: ignore[attr-defined]
    fake_pw.synthesize = _synthesize  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyworld", fake_pw)

    sr = 16000
    x = np.ones(sr, dtype=np.float64) * 0.2
    params = ModulationParams(semitones=4.0, pitch_factor=2.0 ** (4.0 / 12.0), formant_factor=1.2)
    y = _modulate_with_pyworld(x, sr, params)

    assert len(y) == len(x)
    # Unvoiced frames stay 0.0, voiced frames scaled by pitch_factor
    assert np.all(captured["f0"][:3] == 0.0)
    assert np.allclose(captured["f0"][3:], 150.0 * params.pitch_factor, rtol=1e-4)
    # Formant peak shifted from bin 40 -> bin 48 (40 * 1.2)
    assert abs(int(np.argmax(captured["sp"][5])) - 48) <= 1
