"""Unit tests for 1 kHz -20 dBFS (±100 ms margin) beep replacement (WF-18, PDF 7.3)."""

from __future__ import annotations

import math

import numpy as np

from audio_worker.beep import (
    BEEP_AMPLITUDE,
    BEEP_FREQ_HZ,
    BEEP_LEVEL_DBFS,
    BEEP_MARGIN_MS,
    BeepReplacer,
    generate_beep_signal,
    replace_intervals_with_beep,
)


def test_generate_beep_frequency_and_dbfs_level() -> None:
    sr = 16000
    n = sr  # 1.0 second
    tone = generate_beep_signal(n, sr)

    assert tone.shape == (n,)
    peak = float(np.max(np.abs(tone)))
    assert math.isclose(peak, BEEP_AMPLITUDE, rel_tol=1e-3)
    assert math.isclose(peak, 0.1, rel_tol=1e-3)

    dbfs = 20.0 * math.log10(peak)
    assert math.isclose(dbfs, BEEP_LEVEL_DBFS, abs_tol=0.05)

    # Verify dominant frequency via FFT == 1000 Hz
    spectrum = np.abs(np.fft.rfft(tone))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    dominant_hz = float(freqs[int(np.argmax(spectrum))])
    assert abs(dominant_hz - BEEP_FREQ_HZ) <= 1.0


def test_beep_margin_100ms_and_exact_length_preservation() -> None:
    sr = 16000
    duration_s = 3.0
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    # Distinct original 300 Hz signal (amplitude 0.6)
    original = (0.6 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.float32)

    # PII span: [1000 ms, 1500 ms] -> expanded with ±100 ms margin => [900 ms, 1600 ms]
    out = replace_intervals_with_beep(original, sr, [(1000, 1500)], margin_ms=BEEP_MARGIN_MS)

    # Exact length preserved (zero sample drift)
    assert out.shape == original.shape
    assert out.dtype == np.float32

    # Region BEFORE 900 ms (0..890 ms) untouched
    assert np.allclose(out[: int(0.89 * sr)], original[: int(0.89 * sr)], atol=1e-6)
    # Region AFTER 1600 ms (1610..3000 ms) untouched
    assert np.allclose(out[int(1.61 * sr) :], original[int(1.61 * sr) :], atol=1e-6)

    # Inner replaced region (920..1580 ms, well inside ±100 ms margin excluding 5 ms edge ramp)
    # must be pure 1 kHz at peak 0.1 (-20 dBFS), with zero 300 Hz leakage!
    inner = out[int(0.92 * sr) : int(1.58 * sr)]
    peak_inner = float(np.max(np.abs(inner)))
    assert math.isclose(peak_inner, 0.1, abs_tol=1e-3)

    spec = np.abs(np.fft.rfft(inner))
    freqs = np.fft.rfftfreq(len(inner), d=1.0 / sr)
    dominant_hz = float(freqs[int(np.argmax(spec))])
    assert abs(dominant_hz - 1000.0) <= 2.5

    # 300 Hz original energy completely suppressed inside the beep region
    bin_300 = int(np.argmin(np.abs(freqs - 300.0)))
    bin_1000 = int(np.argmin(np.abs(freqs - 1000.0)))
    assert spec[bin_300] < spec[bin_1000] * 0.02


def test_beep_merges_adjacent_intervals_and_handles_multichannel() -> None:
    sr = 16000
    stereo = np.full((sr * 2, 2), 0.5, dtype=np.float32)
    replacer = BeepReplacer(margin_ms=100)
    # [500, 700] + [850, 1000] expand to [400, 800] and [750, 1100] -> merged [400, 1100]
    out = replacer.apply(stereo, sr, [(500, 700), (850, 1000)])

    assert out.shape == stereo.shape
    # Bridge region at 825 ms must also be pure 1 kHz -20 dBFS beep (peak <= 0.101)
    bridge = out[int(0.80 * sr) : int(0.85 * sr), 0]
    assert float(np.max(np.abs(bridge))) <= 0.105
    # Both channels identical
    assert np.allclose(out[:, 0], out[:, 1], atol=1e-6)
