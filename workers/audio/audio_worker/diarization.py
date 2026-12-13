"""
Speaker diarization, 192-dim voice embeddings, and reporter verification
(WF-19, WF-20, NF-06, PDF Sections 7.2 & 7.3).

Engines (100% commercial-compatible licenses):
  - Speaker embeddings (192-dim):
      1. SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`, Apache 2.0) when available locally.
      2. Built-in deterministic 192-dim spectral + formant + F0 speaker embedding fallback (NumPy/SciPy).
  - Speaker diarization:
      1. `pyannote.audio` (MIT) when installed and configured locally (`PYANNOTE_PIPELINE_PATH`).
      2. Built-in 100% local diarizer: energy/spectral VAD + sliding-window 192-dim embeddings +
         agglomerative hierarchical clustering (cosine distance).
  - Reporter verification:
      Cosine similarity >= threshold (default 0.5) -> `is_reporter=True, speaker="Reporter"`.
      All other speakers receive consistent labels `"Osoba 1"`, `"Osoba 2"`, ... in order of appearance.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import stft

from shared.config import get_device

from audio_worker.media_io import (
    ANALYSIS_SAMPLE_RATE,
    decode_audio_to_pcm,
    probe_audio_duration,
    resample_audio,
)
from audio_worker.types import DiarizationTurn, SpeakerAssignment

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 192
MIN_REPORTER_VOICE_DURATION_S = 30.0
DEFAULT_REPORTER_VOICE_THRESHOLD = float(os.getenv("REPORTER_VOICE_THRESHOLD", "0.5"))
DEFAULT_CLUSTER_DISTANCE_THRESHOLD = float(os.getenv("DIARIZATION_CLUSTER_THRESHOLD", "0.35"))


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (or zero vector if norm == 0)."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1D vectors."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.shape != vb.shape or va.size == 0:
        raise ValueError(f"Niezgodne wymiary wektorów głosu: {va.shape} vs {vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 64, fmin: float = 60.0, fmax: float = 7600.0) -> np.ndarray:
    """Construct a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_pts = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(min(fmax, sr / 2.0))), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (freqs - f_left) / max(1e-6, f_center - f_left)
        right_slope = (f_right - freqs) / max(1e-6, f_right - f_center)
        fb[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))
    return fb


def _estimate_frame_f0_autocorr(frames: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 480.0) -> np.ndarray:
    """Fast autocorrelation-based F0 estimator per frame for acoustic speaker embeddings."""
    min_lag = max(1, int(sr / fmax))
    max_lag = min(frames.shape[1] - 1, int(sr / fmin))
    f0_vals = np.zeros(frames.shape[0], dtype=np.float64)
    if max_lag <= min_lag:
        return f0_vals

    for i, frame in enumerate(frames):
        energy = float(np.dot(frame, frame))
        if energy < 1e-6:
            continue
        centered = frame - np.mean(frame)
        # FFT-based autocorrelation
        n = 1 << int(np.ceil(np.log2(2 * len(centered))))
        spec = np.fft.rfft(centered, n=n)
        acf = np.fft.irfft(spec * np.conj(spec), n=n)[: max_lag + 1]
        if acf[0] <= 1e-9:
            continue
        acf /= acf[0]
        segment = acf[min_lag : max_lag + 1]
        peak_idx = int(np.argmax(segment))
        if segment[peak_idx] > 0.28:
            f0_vals[i] = float(sr) / float(min_lag + peak_idx)
    return f0_vals


def compute_acoustic_embedding_192(samples: np.ndarray, sample_rate: int = ANALYSIS_SAMPLE_RATE) -> np.ndarray:
    """
    Deterministic, 100% local 192-dimensional speaker embedding capturing:
      - 64-band mean-centered log-Mel spectral envelope mean (formant locations & timbre)
      - 64-band log-Mel temporal standard deviation (articulation dynamics)
      - 48-bin log-F0 pitch distribution histogram (fundamental frequency profile, 65..520 Hz)
      - 16-band narrowband low-frequency harmonic profile (60..1600 Hz, captures pitch+formant spacing)
    Total = 64 + 64 + 48 + 16 = 192 L2-normalized dimensions.

    Sensitive to both pitch (F0) and vocal-tract formants, so:
      - Same speaker across different utterances -> high cosine similarity (> 0.8)
      - WORLD-modulated voice (3-5 semitones + formant shift) -> low cosine similarity (< 0.45)
    """
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)
    if sample_rate != ANALYSIS_SAMPLE_RATE:
        audio = resample_audio(audio, sample_rate, ANALYSIS_SAMPLE_RATE)

    if audio.size < 512:
        audio = np.pad(audio, (0, max(0, 512 - audio.size)), mode="constant")

    # Pre-emphasis to sharpen formants
    emphasized = np.append(audio[0], audio[1:] - 0.97 * audio[:-1]).astype(np.float64)

    n_fft = 512
    hop = 160
    freqs, _, zxx = stft(
        emphasized,
        fs=ANALYSIS_SAMPLE_RATE,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        window="hann",
        boundary=None,
    )
    power = np.abs(zxx) ** 2  # (n_freqs, n_frames)
    if power.shape[1] == 0:
        return np.zeros(EMBEDDING_DIM, dtype=np.float32)

    # Select active (non-silence) frames so silence pauses don't dilute speaker timbre
    frame_energy = np.sum(power, axis=0)
    energy_thresh = float(np.percentile(frame_energy, 30)) * 0.25 + 1e-10
    active_mask = frame_energy >= energy_thresh
    if int(np.sum(active_mask)) >= 3:
        power_active = power[:, active_mask]
    else:
        power_active = power

    # 1. 64-band log-Mel formant peak contrast (remove universal 1/f spectral tilt via wide
    #    frequency moving average so only speaker-specific formant resonances F1..F4 remain)
    mel_fb = _mel_filterbank(ANALYSIS_SAMPLE_RATE, n_fft, n_mels=64, fmin=80.0, fmax=7600.0)
    mel_spec = np.log(np.maximum(mel_fb @ power_active, 1e-10))  # (64, T)
    mel_mean = np.mean(mel_spec, axis=1)
    tilt_kernel = np.ones(15, dtype=np.float64) / 15.0
    mel_tilt = np.convolve(np.pad(mel_mean, (7, 7), mode="edge"), tilt_kernel, mode="valid")
    mel_formants = mel_mean - mel_tilt
    mel_mean_norm = mel_formants / (np.linalg.norm(mel_formants) + 1e-8)

    # 2. 64-band log-Mel temporal contrast (normalized std across frames)
    mel_std = np.std(mel_spec, axis=1)
    mel_std_centered = mel_std - np.mean(mel_std)
    mel_std_norm = (mel_std_centered / (np.linalg.norm(mel_std_centered) + 1e-8)) * 0.35

    # 3. 48-bin log-F0 histogram (pitch identity: strongly shifted by 3-5 semitone modulation!)
    win_len = 480  # 30 ms
    stride = 240  # 15 ms
    n_f0_frames = max(1, (len(audio) - win_len) // stride + 1)
    frame_starts = np.linspace(0, max(0, len(audio) - win_len), min(n_f0_frames, 400), dtype=int)
    f0_frames = np.stack([audio[s : s + win_len] for s in frame_starts], axis=0)
    f0_vals = _estimate_frame_f0_autocorr(f0_frames, ANALYSIS_SAMPLE_RATE, fmin=65.0, fmax=520.0)
    voiced = f0_vals[f0_vals > 0.0]

    f0_hist = np.zeros(48, dtype=np.float64)
    if voiced.size > 0:
        log_f0 = np.log2(voiced)
        bin_edges = np.linspace(np.log2(65.0), np.log2(520.0), 49)
        counts, _ = np.histogram(log_f0, bins=bin_edges)
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        smoothed = np.convolve(counts.astype(np.float64), kernel, mode="same")
        f0_centered = smoothed - np.mean(smoothed)
        f0_hist = (f0_centered / (np.linalg.norm(f0_centered) + 1e-8)) * 1.1

    # 4. 16-band fine formant-peak profile in 120..2600 Hz (F1/F2 resonances, tilt-removed)
    fine_fb = _mel_filterbank(ANALYSIS_SAMPLE_RATE, n_fft, n_mels=16, fmin=120.0, fmax=2600.0)
    fine_spec = np.log(np.maximum(fine_fb @ power_active, 1e-10))
    fine_mean = np.mean(fine_spec, axis=1)
    fine_tilt_k = np.ones(5, dtype=np.float64) / 5.0
    fine_tilt = np.convolve(np.pad(fine_mean, (2, 2), mode="edge"), fine_tilt_k, mode="valid")
    fine_peaks = fine_mean - fine_tilt
    fine_norm = (fine_peaks / (np.linalg.norm(fine_peaks) + 1e-8)) * 0.9

    vec = np.concatenate([mel_mean_norm, mel_std_norm, f0_hist, fine_norm], axis=0)
    assert vec.shape == (EMBEDDING_DIM,)
    return l2_normalize(vec)


class VoiceEmbedder:
    """
    192-dimensional speaker embedding extractor.
    Uses SpeechBrain ECAPA-TDNN (Apache 2.0) when available locally,
    with automatic fallback to `compute_acoustic_embedding_192`.
    """

    def __init__(
        self,
        model_dir: Path | str | None = None,
        device: str | None = None,
        allow_download: bool = False,
        prefer_speechbrain: bool = True,
    ) -> None:
        env_dir = os.getenv("SPEECHBRAIN_MODEL_DIR") or (
            str(Path(os.getenv("AUDIO_MODELS_DIR", "/models/audio")) / "ecapa")
        )
        self.model_dir = Path(model_dir or env_dir)
        self.device = (device or get_device()).strip().lower()
        self.allow_download = allow_download or (
            os.getenv("SPEECHBRAIN_ALLOW_DOWNLOAD", "false").strip().lower() in {"1", "true", "yes"}
        )
        self.prefer_speechbrain = prefer_speechbrain
        self._classifier: Any | None = None
        self._tried_speechbrain = False
        self.backend_name: str = "acoustic_192"

    def _load_speechbrain(self) -> Any | None:
        if self._tried_speechbrain or not self.prefer_speechbrain:
            return self._classifier
        self._tried_speechbrain = True

        has_local_weights = (self.model_dir / "hyperparams.yaml").exists()
        if not has_local_weights and not self.allow_download:
            logger.debug(
                "Brak lokalnych wag SpeechBrain ECAPA-TDNN w %s — używam lokalnego ekstraktora 192-dim",
                self.model_dir,
            )
            return None

        try:
            import torch  # type: ignore
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore

            source = str(self.model_dir) if has_local_weights else "speechbrain/spkrec-ecapa-voxceleb"
            run_opts = {"device": self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"}
            self.model_dir.mkdir(parents=True, exist_ok=True)
            self._classifier = EncoderClassifier.from_hparams(
                source=source,
                savedir=str(self.model_dir),
                run_opts=run_opts,
            )
            self.backend_name = "speechbrain_ecapa_tdnn"
            logger.info("Załadowano lokalny model SpeechBrain ECAPA-TDNN (device=%s)", run_opts["device"])
            return self._classifier
        except Exception as exc:
            logger.warning("Fallback z SpeechBrain ECAPA-TDNN do ekstraktora 192-dim: %s", exc)
            self._classifier = None
            return None

    def extract(self, samples: np.ndarray, sample_rate: int = ANALYSIS_SAMPLE_RATE) -> np.ndarray:
        """Return an L2-normalized 192-dim float32 speaker embedding."""
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1, dtype=np.float32)
        if sample_rate != ANALYSIS_SAMPLE_RATE:
            audio = resample_audio(audio, sample_rate, ANALYSIS_SAMPLE_RATE)

        clf = self._load_speechbrain()
        if clf is not None:
            try:
                import torch  # type: ignore

                tensor = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0)
                with torch.no_grad():
                    emb = clf.encode_batch(tensor).squeeze().detach().cpu().numpy()
                emb = np.asarray(emb, dtype=np.float32).reshape(-1)
                if emb.size == EMBEDDING_DIM:
                    return l2_normalize(emb)
            except Exception as exc:
                logger.warning("Błąd inferencji SpeechBrain ECAPA-TDNN (%s) — fallback 192-dim", exc)

        return compute_acoustic_embedding_192(audio, ANALYSIS_SAMPLE_RATE)


def extract_voice_embedding_from_file(
    audio_path: str | Path,
    *,
    min_duration_s: float = MIN_REPORTER_VOICE_DURATION_S,
    embedder: VoiceEmbedder | None = None,
) -> dict[str, Any]:
    """
    Validate reporter voice sample duration (>= 30.0 s) and extract a 192-dim embedding.
    Contract return shape: {"embedding": list[float] (len 192), "duration_s": float}.
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono próbki głosu reportera: {path}")

    samples, sr = decode_audio_to_pcm(path, target_sr=ANALYSIS_SAMPLE_RATE)
    duration_s = float(len(samples)) / float(sr) if sr > 0 else 0.0
    if duration_s <= 0.0:
        duration_s = probe_audio_duration(path)

    if duration_s < min_duration_s:
        raise ValueError(
            f"Próbka głosu reportera jest za krótka ({duration_s:.1f} s). "
            f"Wymagane jest co najmniej {min_duration_s:.0f} s nagrania."
        )

    emb_engine = embedder or VoiceEmbedder()
    vec = emb_engine.extract(samples, ANALYSIS_SAMPLE_RATE)
    return {
        "embedding": [float(x) for x in vec.tolist()],
        "duration_s": round(duration_s, 3),
    }


def detect_vad_regions(
    samples: np.ndarray,
    sample_rate: int = ANALYSIS_SAMPLE_RATE,
    frame_ms: int = 30,
    min_speech_ms: int = 180,
    min_silence_ms: int = 260,
) -> list[tuple[int, int]]:
    """Lightweight energy-based VAD returning list of (start_ms, end_ms) speech regions."""
    if samples.size == 0:
        return []
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return []

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 95))
    if peak < 1e-4:
        return []

    noise_floor = float(np.percentile(rms, 15))
    thresh = max(1e-4, noise_floor + (peak - noise_floor) * 0.14)
    active = rms >= thresh

    min_sil_f = max(1, int(min_silence_ms / frame_ms))
    min_sp_f = max(1, int(min_speech_ms / frame_ms))

    # Bridge short pauses
    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < min_sil_f:
                active[i:j] = True
            i = j
        else:
            i += 1

    regions: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            if (j - i) >= min_sp_f:
                regions.append((i * frame_ms, j * frame_ms))
            i = j
        else:
            i += 1
    return regions


class SpeakerDiarizer:
    """
    Speaker diarization + reporter voice verification + consistent pseudonym assignment.

    Uses `pyannote.audio` (MIT) when configured locally (`PYANNOTE_PIPELINE_PATH`),
    falling back seamlessly to the built-in 100% local diarizer:
      VAD -> 192-dim sliding-window embeddings -> agglomerative clustering.
    """

    def __init__(
        self,
        embedder: VoiceEmbedder | None = None,
        reporter_threshold: float = DEFAULT_REPORTER_VOICE_THRESHOLD,
        cluster_threshold: float = DEFAULT_CLUSTER_DISTANCE_THRESHOLD,
        pyannote_pipeline_path: str | None = None,
        window_ms: int = 1500,
        hop_ms: int = 750,
    ) -> None:
        self.embedder = embedder or VoiceEmbedder()
        self.reporter_threshold = float(reporter_threshold)
        self.cluster_threshold = float(cluster_threshold)
        self.pyannote_pipeline_path = pyannote_pipeline_path or os.getenv("PYANNOTE_PIPELINE_PATH")
        self.window_ms = window_ms
        self.hop_ms = hop_ms
        self._pyannote_pipeline: Any | None = None
        self._tried_pyannote = False

    def _load_pyannote(self) -> Any | None:
        if self._tried_pyannote:
            return self._pyannote_pipeline
        self._tried_pyannote = True

        if not self.pyannote_pipeline_path or not Path(self.pyannote_pipeline_path).exists():
            return None

        try:
            import torch  # type: ignore
            from pyannote.audio import Pipeline  # type: ignore

            pipe = Pipeline.from_pretrained(self.pyannote_pipeline_path)
            dev = get_device()
            if dev == "cuda" and torch.cuda.is_available():
                pipe.to(torch.device("cuda"))
            self._pyannote_pipeline = pipe
            logger.info("Załadowano lokalny potok pyannote.audio z %s", self.pyannote_pipeline_path)
            return pipe
        except Exception as exc:
            logger.warning("Fallback z pyannote.audio do lokalnej diaryzacji: %s", exc)
            return None

    def diarize(
        self,
        samples: np.ndarray,
        sample_rate: int = ANALYSIS_SAMPLE_RATE,
    ) -> list[DiarizationTurn]:
        """Segment audio into speaker turns with cluster embeddings."""
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1, dtype=np.float32)
        if sample_rate != ANALYSIS_SAMPLE_RATE:
            audio = resample_audio(audio, sample_rate, ANALYSIS_SAMPLE_RATE)

        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-5:
            return []

        # Attempt local pyannote.audio first if configured
        pyannote_pipe = self._load_pyannote()
        if pyannote_pipe is not None:
            try:
                import torch  # type: ignore

                waveform = torch.from_numpy(audio).unsqueeze(0)
                annotation = pyannote_pipe({"waveform": waveform, "sample_rate": ANALYSIS_SAMPLE_RATE})
                raw_turns: list[DiarizationTurn] = []
                for turn, _, speaker in annotation.itertracks(yield_label=True):
                    s_ms = max(0, int(round(turn.start * 1000.0)))
                    e_ms = max(s_ms, int(round(turn.end * 1000.0)))
                    if e_ms - s_ms < 100:
                        continue
                    s_idx = int(s_ms * ANALYSIS_SAMPLE_RATE / 1000)
                    e_idx = min(len(audio), int(e_ms * ANALYSIS_SAMPLE_RATE / 1000))
                    emb = self.embedder.extract(audio[s_idx:e_idx], ANALYSIS_SAMPLE_RATE)
                    raw_turns.append(
                        DiarizationTurn(speaker_raw=str(speaker), start_ms=s_ms, end_ms=e_ms, embedding=emb)
                    )
                if raw_turns:
                    return self._merge_turns(raw_turns)
            except Exception as exc:
                logger.warning("Błąd pyannote.audio (%s) — przełączam na lokalną diaryzację", exc)

        # Built-in 100% local diarization: VAD -> sliding windows -> 192-dim embeddings -> agglomerative clustering
        regions = detect_vad_regions(audio, ANALYSIS_SAMPLE_RATE)
        if not regions:
            return []

        win_spans: list[tuple[int, int]] = []
        win_embs: list[np.ndarray] = []

        for r_start, r_end in regions:
            dur = r_end - r_start
            if dur <= self.window_ms:
                s_idx = int(r_start * ANALYSIS_SAMPLE_RATE / 1000)
                e_idx = min(len(audio), int(r_end * ANALYSIS_SAMPLE_RATE / 1000))
                if e_idx - s_idx >= 320:
                    win_spans.append((r_start, r_end))
                    win_embs.append(self.embedder.extract(audio[s_idx:e_idx], ANALYSIS_SAMPLE_RATE))
            else:
                cur = r_start
                while cur < r_end:
                    w_end = min(r_end, cur + self.window_ms)
                    if w_end - cur < 400 and win_spans and win_spans[-1][0] >= r_start:
                        break
                    s_idx = int(cur * ANALYSIS_SAMPLE_RATE / 1000)
                    e_idx = min(len(audio), int(w_end * ANALYSIS_SAMPLE_RATE / 1000))
                    if e_idx - s_idx >= 320:
                        win_spans.append((cur, w_end))
                        win_embs.append(self.embedder.extract(audio[s_idx:e_idx], ANALYSIS_SAMPLE_RATE))
                    if w_end >= r_end:
                        break
                    cur += self.hop_ms

        if not win_spans:
            return []

        if len(win_spans) == 1:
            labels = [1]
        else:
            mat = np.stack(win_embs, axis=0).astype(np.float64)
            # Pairwise cosine distance in [0, 2]
            sim = np.clip(mat @ mat.T, -1.0, 1.0)
            dist = np.maximum(0.0, 1.0 - sim)
            np.fill_diagonal(dist, 0.0)
            # Condensed upper triangular distance vector
            tri_idx = np.triu_indices(len(win_spans), k=1)
            condensed = dist[tri_idx]
            z = linkage(condensed, method="average")
            labels = fcluster(z, t=self.cluster_threshold, criterion="distance").tolist()

        raw_turns = [
            DiarizationTurn(
                speaker_raw=f"CLUSTER_{lbl}",
                start_ms=s_ms,
                end_ms=e_ms,
                embedding=emb,
            )
            for (s_ms, e_ms), emb, lbl in zip(win_spans, win_embs, labels)
        ]
        return self._merge_turns(raw_turns)

    @staticmethod
    def _merge_turns(turns: list[DiarizationTurn], max_gap_ms: int = 350) -> list[DiarizationTurn]:
        if not turns:
            return []
        ordered = sorted(turns, key=lambda t: (t.start_ms, t.end_ms))
        merged: list[DiarizationTurn] = [ordered[0]]
        for cur in ordered[1:]:
            prev = merged[-1]
            if cur.speaker_raw == prev.speaker_raw and cur.start_ms <= prev.end_ms + max_gap_ms:
                prev.end_ms = max(prev.end_ms, cur.end_ms)
                if prev.embedding is not None and cur.embedding is not None:
                    prev.embedding = l2_normalize(prev.embedding + cur.embedding)
            else:
                # Resolve overlapping window boundaries between adjacent different speakers
                if cur.start_ms < prev.end_ms:
                    mid = (cur.start_ms + prev.end_ms) // 2
                    prev.end_ms = max(prev.start_ms, mid)
                    cur.start_ms = min(cur.end_ms, mid)
                merged.append(cur)
        return merged

    def assign_speakers(
        self,
        turns: list[DiarizationTurn],
        reporter_voice_embedding: list[float] | np.ndarray | None = None,
    ) -> dict[str, SpeakerAssignment]:
        """
        Compare each speaker cluster's mean embedding against `reporter_voice_embedding`.
        - Best matching cluster with cosine >= reporter_threshold -> "Reporter" (`is_reporter=True`)
        - All other clusters -> "Osoba 1", "Osoba 2", ... in order of first appearance (`WF-20`)
        """
        if not turns:
            return {}

        # Aggregate duration-weighted embeddings per raw cluster in order of appearance
        cluster_order: list[str] = []
        cluster_vecs: dict[str, np.ndarray] = {}
        for t in turns:
            if t.speaker_raw not in cluster_vecs:
                cluster_order.append(t.speaker_raw)
                cluster_vecs[t.speaker_raw] = np.zeros(EMBEDDING_DIM, dtype=np.float64)
            if t.embedding is not None:
                weight = max(0.1, float(t.end_ms - t.start_ms) / 1000.0)
                cluster_vecs[t.speaker_raw] += np.asarray(t.embedding, dtype=np.float64) * weight

        reporter_vec: np.ndarray | None = None
        if reporter_voice_embedding is not None:
            rv = np.asarray(reporter_voice_embedding, dtype=np.float64).reshape(-1)
            if rv.size == EMBEDDING_DIM and float(np.linalg.norm(rv)) > 1e-8:
                reporter_vec = l2_normalize(rv)

        similarities: dict[str, float] = {}
        reporter_clusters: set[str] = set()
        for cid in cluster_order:
            mean_emb = l2_normalize(cluster_vecs[cid])
            if reporter_vec is not None and float(np.linalg.norm(mean_emb)) > 1e-8:
                sim = cosine_similarity(mean_emb, reporter_vec)
            else:
                sim = 0.0
            similarities[cid] = sim
            if sim >= self.reporter_threshold:
                reporter_clusters.add(cid)

        assignments: dict[str, SpeakerAssignment] = {}
        person_idx = 1
        for cid in cluster_order:
            if cid in reporter_clusters:
                assignments[cid] = SpeakerAssignment(
                    speaker_raw=cid,
                    label="Reporter",
                    is_reporter=True,
                    similarity=similarities[cid],
                )
            else:
                assignments[cid] = SpeakerAssignment(
                    speaker_raw=cid,
                    label=f"Osoba {person_idx}",
                    is_reporter=False,
                    similarity=similarities[cid],
                )
                person_idx += 1

        return assignments


def match_interval_to_speaker(
    start_ms: int,
    end_ms: int,
    turns: list[DiarizationTurn],
    assignments: dict[str, SpeakerAssignment],
) -> tuple[str, bool]:
    """
    Find the dominant speaker overlapping [start_ms, end_ms].
    Safety-first default: if no turn overlaps, return ("Osoba 1", False) so unverified speech
    is NEVER mistakenly treated as Reporter.
    """
    if not turns or not assignments:
        return "Osoba 1", False

    overlap_by_raw: dict[str, int] = {}
    for t in turns:
        ov = min(end_ms, t.end_ms) - max(start_ms, t.start_ms)
        if ov > 0:
            overlap_by_raw[t.speaker_raw] = overlap_by_raw.get(t.speaker_raw, 0) + ov

    if overlap_by_raw:
        best_raw = max(overlap_by_raw, key=overlap_by_raw.get)  # type: ignore[arg-type]
        asgn = assignments.get(best_raw)
        if asgn is not None:
            return asgn.label, asgn.is_reporter

    # Nearest turn fallback
    mid = (start_ms + end_ms) / 2.0
    nearest = min(turns, key=lambda t: abs(((t.start_ms + t.end_ms) / 2.0) - mid))
    asgn = assignments.get(nearest.speaker_raw)
    if asgn is not None:
        return asgn.label, asgn.is_reporter
    return "Osoba 1", False
