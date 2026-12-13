"""Test fixtures and synthetic voiced speech generator for audio-worker unit tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

# Ensure both repo root (`shared/`) and `workers/audio/` (`audio_worker/`) are importable
AUDIO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = AUDIO_DIR.parents[1]
for p in (str(REPO_ROOT), str(AUDIO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def synthesize_voiced_speech(
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    duration_s: float = 2.0,
    sample_rate: int = 16000,
    amplitude: float = 0.45,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate realistic synthetic voiced speech using a harmonic glottal pulse train
    with subtle natural prosody vibrato filtered through 3 vocal-tract formant resonators.
    Compatible with WORLD vocoder F0/spectral-envelope extraction and speaker verification.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    # Subtle natural pitch contour (±2% vibrato)
    inst_f0 = f0_hz * (1.0 + 0.02 * np.sin(2.0 * math.pi * 3.5 * t))
    phase = 2.0 * math.pi * np.cumsum(inst_f0) / float(sample_rate)

    # Band-limited harmonic glottal source (harmonics up to 4.5 kHz)
    source = np.zeros(n_samples, dtype=np.float64)
    max_harm = min(35, int((sample_rate * 0.42) / max(50.0, f0_hz)))
    for h in range(1, max_harm + 1):
        source += np.sin(h * phase) / (h ** 0.85)
    # Tiny breathiness noise
    source += 0.02 * rng.standard_normal(n_samples)

    # Cascade 3 second-order IIR formant resonators (F1, F2, F3)
    y = source
    bandwidths = (80.0, 110.0, 150.0)
    for freq, bw in zip(formants_hz, bandwidths):
        r = math.exp(-math.pi * bw / float(sample_rate))
        theta = 2.0 * math.pi * freq / float(sample_rate)
        a = np.array([1.0, -2.0 * r * math.cos(theta), r * r], dtype=np.float64)
        b = np.array([1.0 - r], dtype=np.float64)
        y = lfilter(b, a, y)

    # Gentle syllable amplitude modulation (speech-like cadence)
    envelope = 0.7 + 0.3 * np.sin(2.0 * math.pi * 2.8 * t + rng.uniform(0, math.pi))
    y = y * envelope

    peak = float(np.max(np.abs(y)))
    if peak > 1e-9:
        y = y * (amplitude / peak)
    return y.astype(np.float32)
