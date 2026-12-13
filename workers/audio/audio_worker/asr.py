"""Local PL/EN ASR using faster-whisper (MIT) with CUDA/CPU fallback and word timestamps."""

from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from shared.config import get_device

from audio_worker.media_io import ANALYSIS_SAMPLE_RATE, resample_audio
from audio_worker.types import AsrSegment, WordTimestamp

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = {"pl", "en"}


def _default_model_cache_dir() -> Path:
    env_dir = os.getenv("AUDIO_MODELS_DIR") or os.getenv("MODEL_CACHE_DIR")
    if env_dir:
        return Path(env_dir) / "whisper"
    return Path("/models/audio/whisper")


def _select_device_and_compute(
    device: str | None = None,
    compute_type: str | None = None,
) -> tuple[str, str]:
    resolved_device = (device or get_device()).strip().lower()
    if resolved_device != "cuda":
        resolved_device = "cpu"
    if compute_type:
        return resolved_device, compute_type
    env_ct = os.getenv("WHISPER_COMPUTE_TYPE", "").strip()
    if env_ct:
        return resolved_device, env_ct
    return (resolved_device, "float16") if resolved_device == "cuda" else ("cpu", "int8")


def _detect_speech_chunks(
    samples: np.ndarray,
    sample_rate: int = ANALYSIS_SAMPLE_RATE,
    frame_ms: int = 30,
    min_silence_ms: int = 1200,
    min_speech_ms: int = 250,
    energy_ratio: float = 0.08,
) -> list[tuple[int, int]]:
    """Split waveform into speech chunks separated by long pauses for mixed PL/EN detection."""
    if samples.size == 0:
        return []
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return [(0, len(samples))]

    trimmed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95))
    if peak_rms < 1e-4:
        return []

    thresh = max(1e-4, peak_rms * energy_ratio)
    active = rms >= thresh

    min_silence_frames = max(1, int(min_silence_ms / frame_ms))
    min_speech_frames = max(1, int(min_speech_ms / frame_ms))

    # Fill short silence gaps inside continuous speech
    i = 0
    while i < n_frames:
        if not active[i]:
            j = i
            while j < n_frames and not active[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < min_silence_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    chunks: list[tuple[int, int]] = []
    pad_samples = int(0.15 * sample_rate)
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            if (j - i) >= min_speech_frames:
                start_s = max(0, i * frame_len - pad_samples)
                end_s = min(len(samples), j * frame_len + pad_samples)
                if chunks and start_s <= chunks[-1][1]:
                    chunks[-1] = (chunks[-1][0], max(chunks[-1][1], end_s))
                else:
                    chunks.append((start_s, end_s))
            i = j
        else:
            i += 1

    return chunks or [(0, len(samples))]


class AsrTranscriber:
    """
    Local PL/EN ASR wrapper around `faster-whisper` (MIT).

    - Auto-detects Polish and English (including mixed PL/EN recordings).
    - Produces word-level timestamps (`word_timestamps=True`).
    - Uses CUDA (`float16`) when available via `shared.config.get_device()` with
      automatic fallback to CPU (`int8`).
    - Strictly local model execution using local cache directory (no cloud APIs).
    """

    def __init__(
        self,
        model_size_or_path: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        download_root: Path | str | None = None,
        local_files_only: bool | None = None,
        beam_size: int = 5,
        multilingual_chunks: bool = True,
        model: Any | None = None,
    ) -> None:
        self.model_size_or_path = (
            model_size_or_path
            or os.getenv("WHISPER_MODEL_PATH")
            or os.getenv("WHISPER_MODEL_SIZE")
            or "medium"
        )
        self.device, self.compute_type = _select_device_and_compute(device, compute_type)
        self.download_root = Path(download_root) if download_root else _default_model_cache_dir()
        if local_files_only is None:
            env_lfo = os.getenv("WHISPER_LOCAL_FILES_ONLY", "false").strip().lower()
            self.local_files_only = env_lfo in {"1", "true", "yes"}
        else:
            self.local_files_only = local_files_only
        self.beam_size = beam_size
        self.multilingual_chunks = multilingual_chunks
        self._model: Any | None = model

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Brak zainstalowanego pakietu faster-whisper (MIT) wymaganego do rozpoznawania mowy."
            ) from exc

        model_target = self.model_size_or_path
        use_local_only = self.local_files_only
        if Path(model_target).exists():
            use_local_only = True

        self.download_root.mkdir(parents=True, exist_ok=True)

        attempts = [(self.device, self.compute_type)]
        if self.device == "cuda":
            attempts.append(("cpu", "int8"))

        last_err: Exception | None = None
        for dev, ct in attempts:
            try:
                logger.info(
                    "Ładowanie lokalnego modelu faster-whisper '%s' (device=%s, compute_type=%s, local_only=%s)",
                    model_target,
                    dev,
                    ct,
                    use_local_only,
                )
                kwargs: dict[str, Any] = {
                    "device": dev,
                    "compute_type": ct,
                    "download_root": str(self.download_root),
                    "local_files_only": use_local_only,
                }
                if dev == "cpu":
                    env_threads = os.getenv("OMP_NUM_THREADS")
                    try:
                        cpu_threads = int(env_threads) if env_threads else min(8, os.cpu_count() or 4)
                    except ValueError:
                        cpu_threads = min(8, os.cpu_count() or 4)
                    kwargs["cpu_threads"] = max(1, cpu_threads)
                self._model = WhisperModel(model_target, **kwargs)
                self.device = dev
                self.compute_type = ct
                return self._model
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Nie udało się uruchomić faster-whisper na %s (%s): %s — próba fallbacku",
                    dev,
                    ct,
                    exc,
                )

        raise RuntimeError(f"Nie udało się załadować modelu faster-whisper: {last_err}") from last_err

    def _transcribe_slice(
        self,
        model: Any,
        audio_16k: np.ndarray,
        offset_ms: int = 0,
        language: str | None = None,
    ) -> list[AsrSegment]:
        duration_ms = int(round(len(audio_16k) * 1000.0 / ANALYSIS_SAMPLE_RATE))
        transcribe_kwargs: dict[str, Any] = {
            "language": language,
            "task": "transcribe",
            "beam_size": self.beam_size,
            "word_timestamps": True,
            "vad_filter": True,
            "condition_on_previous_text": True,
        }

        try:
            sig = inspect.signature(model.transcribe)
            if "multilingual" in sig.parameters and language is None:
                transcribe_kwargs["multilingual"] = True
        except Exception:
            pass

        segments_iter, info = model.transcribe(audio_16k, **transcribe_kwargs)
        detected_lang = getattr(info, "language", None) or "pl"
        if detected_lang not in SUPPORTED_LANGUAGES:
            # Prefer PL or EN if auto-detected language has low confidence on short clip
            all_probs = getattr(info, "all_language_probs", None)
            if all_probs:
                filtered = {lang: prob for lang, prob in all_probs if lang in SUPPORTED_LANGUAGES}
                if filtered:
                    detected_lang = max(filtered, key=filtered.get)  # type: ignore[arg-type]

        results: list[AsrSegment] = []
        for seg in segments_iter:
            seg_text = (getattr(seg, "text", "") or "").strip()
            if not seg_text:
                continue
            seg_lang = getattr(seg, "language", None) or detected_lang
            seg_start = offset_ms + max(0, int(round(float(getattr(seg, "start", 0.0)) * 1000.0)))
            seg_end = offset_ms + min(
                duration_ms,
                max(
                    int(round(float(getattr(seg, "start", 0.0)) * 1000.0)),
                    int(round(float(getattr(seg, "end", 0.0)) * 1000.0)),
                ),
            )

            words: list[WordTimestamp] = []
            raw_words = getattr(seg, "words", None) or []
            for w in raw_words:
                w_text = (getattr(w, "word", "") or "").strip()
                if not w_text:
                    continue
                w_start = offset_ms + max(0, int(round(float(getattr(w, "start", 0.0)) * 1000.0)))
                w_end = offset_ms + min(
                    duration_ms,
                    max(
                        int(round(float(getattr(w, "start", 0.0)) * 1000.0)),
                        int(round(float(getattr(w, "end", 0.0)) * 1000.0)),
                    ),
                )
                w_prob = float(getattr(w, "probability", 1.0))
                words.append(
                    WordTimestamp(
                        word=w_text,
                        start_ms=w_start,
                        end_ms=max(w_start, w_end),
                        probability=w_prob,
                        language=seg_lang,
                    )
                )

            if not words:
                # Synthesize proportional word timestamps if the backend omitted them
                tokens = seg_text.split()
                span = max(1, seg_end - seg_start)
                total_chars = max(1, sum(len(t) for t in tokens))
                cursor = seg_start
                for token in tokens:
                    w_dur = max(1, int(round(span * len(token) / total_chars)))
                    w_end = min(seg_end, cursor + w_dur)
                    words.append(
                        WordTimestamp(
                            word=token,
                            start_ms=cursor,
                            end_ms=max(cursor, w_end),
                            probability=1.0,
                            language=seg_lang,
                        )
                    )
                    cursor = w_end

            results.append(
                AsrSegment(
                    text=seg_text,
                    start_ms=min(seg_start, words[0].start_ms),
                    end_ms=max(seg_end, words[-1].end_ms),
                    language=seg_lang,
                    words=words,
                )
            )

        return results

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = ANALYSIS_SAMPLE_RATE,
        language: str | None = None,
    ) -> list[AsrSegment]:
        """Transcribe mono audio waveform to word-timestamped PL/EN segments."""
        if samples.size == 0:
            return []

        audio_16k = np.asarray(samples, dtype=np.float32)
        if audio_16k.ndim > 1:
            audio_16k = audio_16k.mean(axis=1, dtype=np.float32)
        if sample_rate != ANALYSIS_SAMPLE_RATE:
            audio_16k = resample_audio(audio_16k, sample_rate, ANALYSIS_SAMPLE_RATE)

        if float(np.max(np.abs(audio_16k))) < 1e-5:
            return []

        model = self._load_model()

        # Check if model natively supports per-segment multilingual detection
        supports_multilingual = False
        try:
            supports_multilingual = "multilingual" in inspect.signature(model.transcribe).parameters
        except Exception:
            supports_multilingual = False

        if self.multilingual_chunks and language is None and not supports_multilingual:
            chunks = _detect_speech_chunks(audio_16k, ANALYSIS_SAMPLE_RATE)
            if len(chunks) > 1:
                all_segments: list[AsrSegment] = []
                for start_s, end_s in chunks:
                    offset_ms = int(round(start_s * 1000.0 / ANALYSIS_SAMPLE_RATE))
                    chunk_segments = self._transcribe_slice(
                        model, audio_16k[start_s:end_s], offset_ms=offset_ms, language=None
                    )
                    all_segments.extend(chunk_segments)
                all_segments.sort(key=lambda s: (s.start_ms, s.end_ms))
                return all_segments

        return self._transcribe_slice(model, audio_16k, offset_ms=0, language=language)
