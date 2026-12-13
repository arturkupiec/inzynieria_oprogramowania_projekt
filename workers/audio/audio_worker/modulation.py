"""
Irreversible voice modulation using the WORLD vocoder (`pyworld`, MIT)
(WF-19, NF-06, PDF Section 7.3, Test T-10).

Specifications:
  - Pitch shift: random 3–5 semitones, randomly up (+3..+5) or down (-5..-3)
  - Formant shift: random spectral envelope warping factor (distinct from 1.0)
  - Separate cryptographically random parameters per speaker AND per task
    (`secrets.SystemRandom` -> irreversible!)
  - Reporter's voice remains 100% untouched.
  - Exact sample length and A/V synchronization preserved.
"""

from __future__ import annotations

import logging
import math
import random
import secrets
from typing import Iterable

import numpy as np
from scipy.signal import istft, stft

from audio_worker.types import DiarizationTurn, ModulationParams, SpeakerAssignment

logger = logging.getLogger(__name__)

MIN_SEMITONES = 3.0
MAX_SEMITONES = 5.0
# Formant warp ranges well separated from 1.0 so vocal tract timbre changes strongly
FORMANT_DOWN_RANGE = (0.76, 0.86)
FORMANT_UP_RANGE = (1.16, 1.30)
WORLD_FRAME_PERIOD_MS = 5.0


def _has_pyworld() -> bool:
    try:
        import pyworld  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def sample_modulation_params(
    speaker_label: str = "",
    rng: random.Random | None = None,
) -> ModulationParams:
    """
    Draw fresh irreversible random modulation parameters:
      - Pitch shift magnitude uniformly in [3.0, 5.0] semitones, randomly up or down.
      - Formant warp factor uniformly in [0.76, 0.86] (down) or [1.16, 1.30] (up).
    Uses `secrets.SystemRandom()` by default so parameters are non-recoverable.
    """
    gen = rng if rng is not None else secrets.SystemRandom()
    direction = gen.choice((-1.0, 1.0))
    magnitude = gen.uniform(MIN_SEMITONES, MAX_SEMITONES)
    semitones = direction * magnitude
    pitch_factor = float(2.0 ** (semitones / 12.0))

    # Shift formants in the same perceptual direction as pitch (longer vocal tract for lower voice,
    # shorter for higher voice) with independent random magnitude for naturalness & strong T-10 resistance
    if direction < 0:
        formant_factor = float(gen.uniform(*FORMANT_DOWN_RANGE))
    else:
        formant_factor = float(gen.uniform(*FORMANT_UP_RANGE))

    return ModulationParams(
        semitones=round(semitones, 4),
        pitch_factor=pitch_factor,
        formant_factor=formant_factor,
        speaker_label=speaker_label,
    )


def _warp_spectral_envelope(sp: np.ndarray, formant_factor: float) -> np.ndarray:
    """
    Warp WORLD spectral envelope `sp` (shape: [T, F]) along the frequency axis
    by `formant_factor` (>1.0 shifts formants higher, <1.0 shifts formants lower).
    """
    n_frames, n_bins = sp.shape
    freqs = np.arange(n_bins, dtype=np.float64)
    src_freqs = freqs / float(formant_factor)
    valid_max = float(n_bins - 1)
    src_clamped = np.clip(src_freqs, 0.0, valid_max)

    idx_lo = np.floor(src_clamped).astype(np.int64)
    idx_hi = np.minimum(idx_lo + 1, n_bins - 1)
    frac = src_clamped - idx_lo

    warped = sp[:, idx_lo] * (1.0 - frac)[None, :] + sp[:, idx_hi] * frac[None, :]

    # Gently attenuate extrapolated upper bins when formant_factor < 1.0 to avoid harsh aliasing
    if formant_factor < 1.0:
        oob = src_freqs > valid_max
        if np.any(oob):
            decay = np.exp(-0.08 * (src_freqs[oob] - valid_max))
            warped[:, oob] *= decay[None, :]

    return np.ascontiguousarray(np.maximum(warped, 1e-16), dtype=np.float64)


def _modulate_with_pyworld(
    samples_f64: np.ndarray,
    sample_rate: int,
    params: ModulationParams,
) -> np.ndarray:
    """Modulate mono float64 waveform using the WORLD vocoder (`pyworld`, MIT)."""
    import pyworld as pw  # type: ignore

    x = np.ascontiguousarray(samples_f64, dtype=np.float64)
    if x.size < int(sample_rate * 0.05):
        return x.copy()

    # Fast high-quality F0 estimation (DIO + StoneMask)
    f0_raw, time_axis = pw.dio(x, sample_rate, frame_period=WORLD_FRAME_PERIOD_MS)
    f0 = pw.stonemask(x, f0_raw, time_axis, sample_rate)
    sp = pw.cheaptrick(x, f0, time_axis, sample_rate)
    ap = pw.d4c(x, f0, time_axis, sample_rate)

    # Shift voiced F0 by pitch_factor (3..5 semitones up/down), keep unvoiced frames at 0.0
    f0_mod = f0.copy()
    voiced = f0_mod > 0.0
    f0_mod[voiced] = np.clip(f0_mod[voiced] * params.pitch_factor, 55.0, 560.0)

    # Warp spectral envelope for formant shift
    sp_mod = _warp_spectral_envelope(sp, params.formant_factor)

    # Keep aperiodicity valid in [0, 1]
    ap_mod = np.ascontiguousarray(np.clip(ap, 0.0, 1.0), dtype=np.float64)

    y = pw.synthesize(f0_mod, sp_mod, ap_mod, sample_rate, frame_period=WORLD_FRAME_PERIOD_MS)

    # Match exact length to input
    if len(y) > len(x):
        y = y[: len(x)]
    elif len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)), mode="constant")
    return y


def _phase_vocoder_time_stretch(
    x: np.ndarray,
    sample_rate: int,
    rate: float,
    nperseg: int = 1024,
) -> np.ndarray:
    """Phase-coherent STFT time-stretching by `rate` (>1 speeds up, <1 slows down)."""
    hop = nperseg // 4
    _, _, zxx = stft(x, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    n_bins, n_frames = zxx.shape
    if n_frames < 2:
        return x.copy()

    time_steps = np.arange(0.0, n_frames - 1, rate, dtype=np.float64)
    n_out = len(time_steps)
    out_spec = np.zeros((n_bins, n_out), dtype=np.complex128)

    omega = 2.0 * math.pi * hop * np.arange(n_bins, dtype=np.float64) / float(nperseg)
    phase_acc = np.angle(zxx[:, 0]).copy()

    for idx, step in enumerate(time_steps):
        i0 = int(math.floor(step))
        i1 = min(i0 + 1, n_frames - 1)
        frac = step - i0

        mag0 = np.abs(zxx[:, i0])
        mag1 = np.abs(zxx[:, i1])
        mag = (1.0 - frac) * mag0 + frac * mag1

        dphi = np.angle(zxx[:, i1]) - np.angle(zxx[:, i0]) - omega
        dphi = dphi - 2.0 * math.pi * np.round(dphi / (2.0 * math.pi))
        true_freq = omega + dphi
        if idx > 0:
            phase_acc += true_freq

        out_spec[:, idx] = mag * np.exp(1j * phase_acc)

    _, y = istft(out_spec, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    return y


def _modulate_spectral_fallback(
    samples_f64: np.ndarray,
    sample_rate: int,
    params: ModulationParams,
) -> np.ndarray:
    """
    Phase-coherent pitch + formant modulation fallback used only when `pyworld`
    C extension is not installed in the current environment.
    1. Phase-vocoder time-stretches by `1 / pitch_factor` and resamples back to exact
       original sample count (cleanly shifts F0 and harmonics by `pitch_factor`).
    2. Warps the residual spectral envelope so formants sit at `formant_factor`.
    """
    x = np.ascontiguousarray(samples_f64, dtype=np.float64)
    n_samples = len(x)
    if n_samples < 512:
        return x.copy()

    nperseg = min(1024, max(256, 1 << int(math.log2(max(256, n_samples // 4)))))

    # Step 1: Phase-coherent pitch shift via time-stretch + resampling
    stretched = _phase_vocoder_time_stretch(x, sample_rate, rate=1.0 / params.pitch_factor, nperseg=nperseg)
    if len(stretched) < 16:
        return x.copy()

    src_idx = np.linspace(0.0, len(stretched) - 1, n_samples, dtype=np.float64)
    y_pitch = np.interp(src_idx, np.arange(len(stretched), dtype=np.float64), stretched)

    # Step 2: Apply independent formant-envelope warp relative to pitch_factor
    rel_formant = float(params.formant_factor / params.pitch_factor)
    if abs(rel_formant - 1.0) > 0.02:
        hop = nperseg // 4
        _, _, zxx = stft(y_pitch, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
        mag = np.abs(zxx)
        phase = np.angle(zxx)
        n_bins, n_frames = mag.shape
        freqs = np.arange(n_bins, dtype=np.float64)
        src_env = np.clip(freqs / rel_formant, 0.0, n_bins - 1)
        env_win = max(7, n_bins // 24)
        kernel = np.ones(env_win, dtype=np.float64) / float(env_win)
        out_mag = np.zeros_like(mag)
        for t in range(n_frames):
            m_col = mag[:, t]
            env = np.convolve(m_col, kernel, mode="same") + 1e-9
            warped_env = np.interp(src_env, freqs, env)
            out_mag[:, t] = m_col * (warped_env / env)
        _, y = istft(out_mag * np.exp(1j * phase), fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, window="hann")
    else:
        y = y_pitch

    if len(y) > n_samples:
        y = y[:n_samples]
    elif len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)), mode="constant")
    return y


class VoiceModulator:
    """
    Irreversible voice modulator backed by WORLD vocoder (`pyworld`, MIT).
    Preserves exact signal length and RMS loudness while applying per-speaker,
    per-task random 3–5 semitone pitch shifts and formant warping.
    """

    def __init__(self, use_pyworld: bool = True, rng: random.Random | None = None) -> None:
        self.use_pyworld = use_pyworld and _has_pyworld()
        self._rng = rng
        self.backend_name = "pyworld" if self.use_pyworld else "stft_fallback"
        if use_pyworld and not self.use_pyworld:
            logger.warning("Pakiet pyworld niedostępny — używam fallbacku spektralnego STFT")

    def sample_params(self, speaker_label: str = "") -> ModulationParams:
        return sample_modulation_params(speaker_label=speaker_label, rng=self._rng)

    def modulate(
        self,
        samples: np.ndarray,
        sample_rate: int,
        params: ModulationParams | None = None,
    ) -> tuple[np.ndarray, ModulationParams]:
        """Modulate a single speaker's audio waveform and return (modulated_float32, params)."""
        arr = np.asarray(samples, dtype=np.float64)
        used_params = params or self.sample_params()
        if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-6:
            return arr.astype(np.float32), used_params

        orig_rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))

        if self.use_pyworld:
            y = _modulate_with_pyworld(arr, sample_rate, used_params)
        else:
            y = _modulate_spectral_fallback(arr, sample_rate, used_params)

        # Preserve perceived loudness and prevent clipping
        new_rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        if new_rms > 1e-8:
            gain = min(3.0, orig_rms / new_rms)
            y = y * gain
        peak = float(np.max(np.abs(y)))
        if peak > 0.98:
            y = y * (0.98 / peak)

        assert len(y) == len(arr), "Voice modulation must preserve exact sample length"
        return y.astype(np.float32), used_params

    def modulate_turns(
        self,
        samples: np.ndarray,
        sample_rate: int,
        turns: Iterable[DiarizationTurn],
        assignments: dict[str, SpeakerAssignment],
        *,
        speaker_params_cache: dict[str, ModulationParams] | None = None,
        crossfade_ms: float = 10.0,
    ) -> tuple[np.ndarray, dict[str, ModulationParams]]:
        """
        Modulate every non-reporter speaker turn in `samples` using distinct random
        parameters per speaker. Reporter turns (`is_reporter=True`) are left untouched.
        """
        arr = np.asarray(samples, dtype=np.float32)
        out = arr.copy()
        if arr.size == 0:
            return out, dict(speaker_params_cache or {})

        params_by_speaker: dict[str, ModulationParams] = dict(speaker_params_cache or {})
        num_samples = len(out)
        xfade_max = max(0, int(round(sample_rate * crossfade_ms / 1000.0)))

        for turn in turns:
            asgn = assignments.get(turn.speaker_raw)
            if asgn is not None and asgn.is_reporter:
                # Reporter voice MUST remain completely unaltered (WF-19)
                continue

            speaker_label = asgn.label if asgn is not None else "Osoba 1"
            if speaker_label not in params_by_speaker:
                params_by_speaker[speaker_label] = self.sample_params(speaker_label=speaker_label)

            s_idx = max(0, min(num_samples, int(round(turn.start_ms * sample_rate / 1000.0))))
            e_idx = max(s_idx, min(num_samples, int(round(turn.end_ms * sample_rate / 1000.0))))
            seg_len = e_idx - s_idx
            if seg_len < int(sample_rate * 0.05):
                continue

            mod_seg, _ = self.modulate(
                arr[s_idx:e_idx],
                sample_rate=sample_rate,
                params=params_by_speaker[speaker_label],
            )

            # Smooth boundary crossfade (10 ms) to avoid clicks between speakers
            mask = np.ones(seg_len, dtype=np.float32)
            xfade = min(xfade_max, seg_len // 4)
            if xfade > 1:
                ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xfade)))).astype(np.float32)
                if s_idx > 0:
                    mask[:xfade] = ramp
                if e_idx < num_samples:
                    mask[-xfade:] = ramp[::-1]

            out[s_idx:e_idx] = out[s_idx:e_idx] * (1.0 - mask) + mod_seg * mask

        return out, params_by_speaker
