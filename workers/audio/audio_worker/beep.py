"""
PII audio replacement with a 1 kHz sinusoidal tone at -20 dBFS (WF-18, PDF Section 7.3).

Specifications:
  - Tone frequency: 1000 Hz (1 kHz) pure sine wave
  - Level: -20 dBFS -> peak amplitude = 10^(-20/20) = 0.1
  - Margin: 100 ms before AND 100 ms after each PII interval
  - Smooth edge crossfade (default 5 ms) to prevent clicks/pops
  - Exact preservation of sample count and audio/video synchronization
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

BEEP_FREQ_HZ = 1000.0
BEEP_LEVEL_DBFS = -20.0
BEEP_AMPLITUDE = 10.0 ** (BEEP_LEVEL_DBFS / 20.0)  # Exact peak amplitude = 0.1
BEEP_MARGIN_MS = 100
DEFAULT_EDGE_FADE_MS = 5.0


def dbfs_to_amplitude(dbfs: float) -> float:
    """Convert dBFS peak level (e.g. -20.0) to linear amplitude in [0, 1]."""
    return float(10.0 ** (dbfs / 20.0))


def generate_beep_signal(
    num_samples: int,
    sample_rate: int,
    freq_hz: float = BEEP_FREQ_HZ,
    level_dbfs: float = BEEP_LEVEL_DBFS,
    phase_offset_rad: float = 0.0,
) -> np.ndarray:
    """Generate a pure sinusoidal tone of exact length `num_samples`."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    amplitude = dbfs_to_amplitude(level_dbfs)
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
    tone = amplitude * np.sin(2.0 * math.pi * float(freq_hz) * t + phase_offset_rad)
    return tone.astype(np.float32)


def expand_and_merge_intervals_ms(
    intervals_ms: Iterable[tuple[int, int]],
    total_duration_ms: int,
    margin_ms: int = BEEP_MARGIN_MS,
) -> list[tuple[int, int]]:
    """Expand each (start_ms, end_ms) by ±margin_ms, clamp to [0, total_duration_ms], and merge overlaps."""
    expanded: list[tuple[int, int]] = []
    for start_ms, end_ms in intervals_ms:
        s = max(0, int(start_ms) - int(margin_ms))
        e = min(int(total_duration_ms), int(end_ms) + int(margin_ms))
        if e > s:
            expanded.append((s, e))

    if not expanded:
        return []

    expanded.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [expanded[0]]
    for s, e in expanded[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def replace_intervals_with_beep(
    samples: np.ndarray,
    sample_rate: int,
    intervals_ms: Iterable[tuple[int, int]],
    *,
    freq_hz: float = BEEP_FREQ_HZ,
    level_dbfs: float = BEEP_LEVEL_DBFS,
    margin_ms: int = BEEP_MARGIN_MS,
    fade_ms: float = DEFAULT_EDGE_FADE_MS,
) -> np.ndarray:
    """
    Replace each interval in `intervals_ms` (expanded by ±margin_ms) with a
    1 kHz -20 dBFS sine wave while preserving exact array shape and sample length.

    Edge smoothing (`fade_ms`) is applied only at the outer 5 ms of the margin
    so 100% of the inner PII speech interval is completely muted and replaced.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    out = arr.copy()
    num_samples = out.shape[0]
    total_duration_ms = int(round(num_samples * 1000.0 / float(sample_rate)))

    merged = expand_and_merge_intervals_ms(
        intervals_ms=intervals_ms,
        total_duration_ms=total_duration_ms,
        margin_ms=margin_ms,
    )
    if not merged:
        return out

    fade_samples_max = max(0, int(round(sample_rate * fade_ms / 1000.0)))
    is_multichannel = out.ndim > 1

    for start_ms, end_ms in merged:
        start_idx = max(0, min(num_samples, int(round(start_ms * sample_rate / 1000.0))))
        end_idx = max(start_idx, min(num_samples, int(round(end_ms * sample_rate / 1000.0))))
        seg_len = end_idx - start_idx
        if seg_len <= 0:
            continue

        tone = generate_beep_signal(
            num_samples=seg_len,
            sample_rate=sample_rate,
            freq_hz=freq_hz,
            level_dbfs=level_dbfs,
        )

        # Build raised-cosine crossfade mask (1.0 = full beep, 0.0 = original)
        mask = np.ones(seg_len, dtype=np.float32)
        fade_len = min(fade_samples_max, seg_len // 4)
        if fade_len > 1:
            ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_len)))).astype(np.float32)
            if start_idx > 0:
                mask[:fade_len] = ramp
            if end_idx < num_samples:
                mask[-fade_len:] = ramp[::-1]

        if is_multichannel:
            m = mask[:, None]
            t_mc = tone[:, None]
            out[start_idx:end_idx] = out[start_idx:end_idx] * (1.0 - m) + t_mc * m
        else:
            out[start_idx:end_idx] = out[start_idx:end_idx] * (1.0 - mask) + tone * mask

    assert out.shape == arr.shape, "Beep replacement must preserve exact sample length"
    return out


class BeepReplacer:
    """Configurable wrapper for 1 kHz -20 dBFS ±100 ms beep replacement."""

    def __init__(
        self,
        freq_hz: float = BEEP_FREQ_HZ,
        level_dbfs: float = BEEP_LEVEL_DBFS,
        margin_ms: int = BEEP_MARGIN_MS,
        fade_ms: float = DEFAULT_EDGE_FADE_MS,
    ) -> None:
        self.freq_hz = freq_hz
        self.level_dbfs = level_dbfs
        self.margin_ms = margin_ms
        self.fade_ms = fade_ms

    def apply(
        self,
        samples: np.ndarray,
        sample_rate: int,
        intervals_ms: Iterable[tuple[int, int]],
    ) -> np.ndarray:
        return replace_intervals_with_beep(
            samples=samples,
            sample_rate=sample_rate,
            intervals_ms=intervals_ms,
            freq_hz=self.freq_hz,
            level_dbfs=self.level_dbfs,
            margin_ms=self.margin_ms,
            fade_ms=self.fade_ms,
        )
