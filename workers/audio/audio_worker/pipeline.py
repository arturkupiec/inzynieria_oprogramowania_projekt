"""
High-level `AudioAnonymizerPipeline` shared by Celery file workers (`workers/audio`)
and the live RTSP streaming service (`live/`).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from shared.enums import SpeechAction

from audio_worker.asr import AsrTranscriber
from audio_worker.beep import BEEP_MARGIN_MS, BeepReplacer
from audio_worker.diarization import (
    ANALYSIS_SAMPLE_RATE,
    DEFAULT_REPORTER_VOICE_THRESHOLD,
    EMBEDDING_DIM,
    SpeakerDiarizer,
    VoiceEmbedder,
    cosine_similarity,
    l2_normalize,
    match_interval_to_speaker,
)
from audio_worker.media_io import resample_audio
from audio_worker.modulation import VoiceModulator
from audio_worker.pii import PiiDetector
from audio_worker.types import (
    AsrSegment,
    DiarizationTurn,
    LiveAudioChunkResult,
    ModulationParams,
    SpeakerAssignment,
    SpeechSegmentRecord,
)

logger = logging.getLogger(__name__)


def _count_words(text: str) -> int:
    return len([tok for tok in text.strip().split() if tok])


class AudioAnonymizerPipeline:
    """
    Complete end-to-end audio anonymization pipeline:
      1. PL/EN ASR with word-level timestamps (`faster-whisper`)
      2. Speaker diarization + reporter voice verification (`pyannote`/local + 192-dim ECAPA-TDNN/acoustic)
      3. PII detection across all 9 `PiiType` categories (`Presidio` + `spaCy` + validators)
      4. Irreversible voice modulation for non-reporters (`pyworld` WORLD vocoder, 3-5 semitones + formants)
      5. 1 kHz -20 dBFS (±100 ms) beep replacement for PII / editor-selected segments
    """

    def __init__(
        self,
        *,
        scope_voice: bool = True,
        reporter_voice_embedding: list[float] | np.ndarray | None = None,
        asr: AsrTranscriber | None = None,
        pii_detector: PiiDetector | None = None,
        embedder: VoiceEmbedder | None = None,
        diarizer: SpeakerDiarizer | None = None,
        modulator: VoiceModulator | None = None,
        beep_replacer: BeepReplacer | None = None,
        reporter_threshold: float = DEFAULT_REPORTER_VOICE_THRESHOLD,
        beep_margin_ms: int = BEEP_MARGIN_MS,
    ) -> None:
        self.scope_voice = scope_voice
        self.reporter_voice_embedding = reporter_voice_embedding
        self.embedder = embedder or VoiceEmbedder()
        self.asr = asr or AsrTranscriber()
        self.pii_detector = pii_detector or PiiDetector()
        self.diarizer = diarizer or SpeakerDiarizer(
            embedder=self.embedder,
            reporter_threshold=reporter_threshold,
        )
        self.modulator = modulator or VoiceModulator()
        self.beep_replacer = beep_replacer or BeepReplacer(margin_ms=beep_margin_ms)

        # Stateful caches for live RTSP streaming across consecutive chunks
        self._live_speaker_centroids: dict[str, np.ndarray] = {}
        self._live_speaker_params: dict[str, ModulationParams] = {}
        self._live_next_person_idx: int = 1

    def reset_live_state(self) -> None:
        """Reset per-stream speaker identity and modulation caches for a new live RTSP session."""
        self._live_speaker_centroids.clear()
        self._live_speaker_params.clear()
        self._live_next_person_idx = 1

    def _ensure_non_reporter_turns(
        self,
        turns: list[DiarizationTurn],
        assignments: dict[str, SpeakerAssignment],
        segments: list[SpeechSegmentRecord],
        duration_ms: int,
    ) -> tuple[list[DiarizationTurn], dict[str, SpeakerAssignment]]:
        """
        Safety-first guarantee: ensure every non-reporter ASR segment is covered by
        a non-reporter modulation turn even if energy VAD missed quiet speech.
        """
        out_turns = list(turns)
        out_assignments = dict(assignments)

        for seg in segments:
            if seg.is_reporter:
                continue
            covered = any(
                min(seg.end_ms, t.end_ms) - max(seg.start_ms, t.start_ms) > 0
                for t in out_turns
                if not (out_assignments.get(t.speaker_raw) and out_assignments[t.speaker_raw].is_reporter)
            )
            if not covered and seg.end_ms > seg.start_ms:
                raw_key = f"SEG_{seg.speaker}"
                if raw_key not in out_assignments:
                    out_assignments[raw_key] = SpeakerAssignment(
                        speaker_raw=raw_key,
                        label=seg.speaker,
                        is_reporter=False,
                        similarity=0.0,
                    )
                out_turns.append(
                    DiarizationTurn(
                        speaker_raw=raw_key,
                        start_ms=max(0, seg.start_ms),
                        end_ms=min(duration_ms, seg.end_ms),
                    )
                )
        return out_turns, out_assignments

    def process_waveform(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        reporter_voice_embedding: list[float] | np.ndarray | None = None,
        scope_voice: bool | None = None,
        precomputed_asr: list[AsrSegment] | None = None,
    ) -> tuple[np.ndarray, list[SpeechSegmentRecord], dict[str, Any]]:
        """
        Run full offline anonymization on mono float PCM audio.
        Returns `(anonymized_samples_float32, speech_segment_records, metadata)`.
        """
        t0 = time.monotonic()
        active_scope = self.scope_voice if scope_voice is None else scope_voice
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1, dtype=np.float32)

        duration_s = float(len(arr)) / float(sample_rate) if sample_rate > 0 else 0.0
        duration_ms = int(round(duration_s * 1000.0))

        if not active_scope or arr.size == 0:
            return (
                arr.copy(),
                [],
                {
                    "words_removed": 0,
                    "duration_s": round(duration_s, 3),
                    "processing_s": round(time.monotonic() - t0, 3),
                    "speaker_map": {},
                },
            )

        reporter_emb = (
            reporter_voice_embedding
            if reporter_voice_embedding is not None
            else self.reporter_voice_embedding
        )

        # 16 kHz mono view for ASR and diarization
        analysis_16k = (
            arr if sample_rate == ANALYSIS_SAMPLE_RATE else resample_audio(arr, sample_rate, ANALYSIS_SAMPLE_RATE)
        )

        # 1. ASR (PL/EN auto-detect with word timestamps)
        asr_segments = (
            precomputed_asr
            if precomputed_asr is not None
            else self.asr.transcribe(analysis_16k, ANALYSIS_SAMPLE_RATE)
        )

        # 2. Speaker diarization + reporter verification
        turns = self.diarizer.diarize(analysis_16k, ANALYSIS_SAMPLE_RATE)
        assignments = self.diarizer.assign_speakers(turns, reporter_voice_embedding=reporter_emb)

        # 3. PII detection & SpeechSegmentRecord construction
        speech_records: list[SpeechSegmentRecord] = []
        for asr_seg in asr_segments:
            speaker_label, is_reporter = match_interval_to_speaker(
                asr_seg.start_ms, asr_seg.end_ms, turns, assignments
            )
            seg_records = self.pii_detector.split_segment_records(
                segment=asr_seg,
                speaker=speaker_label,
                is_reporter=is_reporter,
            )
            speech_records.extend(seg_records)

        speech_records.sort(key=lambda r: (r.start_ms, r.end_ms))

        # 4. Irreversible voice modulation (non-reporters only; reporter untouched)
        mod_turns, mod_assignments = self._ensure_non_reporter_turns(
            turns, assignments, speech_records, duration_ms
        )
        modulated, speaker_params = self.modulator.modulate_turns(
            arr,
            sample_rate=sample_rate,
            turns=mod_turns,
            assignments=mod_assignments,
        )

        # 5. Replace PII intervals (`action == 'beep'`) with 1 kHz -20 dBFS ±100 ms tone
        beep_intervals = [
            (rec.start_ms, rec.end_ms)
            for rec in speech_records
            if rec.action == SpeechAction.BEEP and rec.end_ms > rec.start_ms
        ]
        anonymized = self.beep_replacer.apply(modulated, sample_rate, beep_intervals)

        words_removed = sum(
            max(1, _count_words(rec.text))
            for rec in speech_records
            if rec.action == SpeechAction.BEEP
        )
        speaker_map = {k: v.label for k, v in assignments.items()}
        elapsed = time.monotonic() - t0

        return (
            anonymized,
            speech_records,
            {
                "words_removed": words_removed,
                "duration_s": round(duration_s, 3),
                "processing_s": round(elapsed, 3),
                "speaker_map": speaker_map,
                "modulated_speakers": sorted(speaker_params.keys()),
            },
        )

    def render_with_segments(
        self,
        samples: np.ndarray,
        sample_rate: int,
        segments: list[SpeechSegmentRecord],
        *,
        reporter_voice_embedding: list[float] | np.ndarray | None = None,
        scope_voice: bool | None = None,
    ) -> tuple[np.ndarray, int]:
        """
        Re-render final audio from the decrypted original according to the editor's
        reviewed `SpeechSegmentRecord` list (respecting keep/beep toggles and manual beeps).
        """
        active_scope = self.scope_voice if scope_voice is None else scope_voice
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1, dtype=np.float32)

        if not active_scope or arr.size == 0:
            return arr.copy(), 0

        reporter_emb = (
            reporter_voice_embedding
            if reporter_voice_embedding is not None
            else self.reporter_voice_embedding
        )
        duration_ms = int(round(len(arr) * 1000.0 / float(sample_rate)))

        # Diarize & verify reporter so non-reporter speech outside transcript segments is also modulated
        analysis_16k = (
            arr if sample_rate == ANALYSIS_SAMPLE_RATE else resample_audio(arr, sample_rate, ANALYSIS_SAMPLE_RATE)
        )
        turns = self.diarizer.diarize(analysis_16k, ANALYSIS_SAMPLE_RATE)
        assignments = self.diarizer.assign_speakers(turns, reporter_voice_embedding=reporter_emb)

        # Ensure every non-reporter speech segment is modulated
        mod_turns, mod_assignments = self._ensure_non_reporter_turns(
            turns, assignments, segments, duration_ms
        )
        modulated, _ = self.modulator.modulate_turns(
            arr,
            sample_rate=sample_rate,
            turns=mod_turns,
            assignments=mod_assignments,
        )

        # Apply 1 kHz -20 dBFS beep ONLY to segments currently marked 'beep'
        beep_intervals = [
            (seg.start_ms, seg.end_ms)
            for seg in segments
            if seg.action == SpeechAction.BEEP and seg.end_ms > seg.start_ms
        ]
        rendered = self.beep_replacer.apply(modulated, sample_rate, beep_intervals)

        words_removed = sum(
            max(1, _count_words(seg.text)) if seg.text.strip() else 1
            for seg in segments
            if seg.action == SpeechAction.BEEP
        )
        return rendered, words_removed

    def _match_live_speaker(
        self,
        embedding: np.ndarray,
        reporter_vec: np.ndarray | None,
    ) -> tuple[str, bool]:
        """Assign consistent speaker pseudonym across live RTSP chunks."""
        if reporter_vec is not None and float(np.linalg.norm(embedding)) > 1e-8:
            if cosine_similarity(embedding, reporter_vec) >= self.diarizer.reporter_threshold:
                return "Reporter", True

        best_label: str | None = None
        best_sim = -1.0
        for label, centroid in self._live_speaker_centroids.items():
            sim = cosine_similarity(embedding, centroid)
            if sim > best_sim:
                best_sim = sim
                best_label = label

        match_thresh = 1.0 - self.diarizer.cluster_threshold
        if best_label is not None and best_sim >= match_thresh:
            # Update running centroid
            self._live_speaker_centroids[best_label] = l2_normalize(
                0.7 * self._live_speaker_centroids[best_label] + 0.3 * embedding
            )
            return best_label, False

        new_label = f"Osoba {self._live_next_person_idx}"
        self._live_next_person_idx += 1
        self._live_speaker_centroids[new_label] = l2_normalize(embedding)
        return new_label, False

    def process_live_chunk(
        self,
        samples: np.ndarray,
        sample_rate: int = ANALYSIS_SAMPLE_RATE,
        *,
        reporter_voice_embedding: list[float] | np.ndarray | None = None,
    ) -> LiveAudioChunkResult:
        """
        Streaming-friendly audio anonymization for the live RTSP 10-second buffer.
        Maintains consistent per-stream modulation parameters and speaker labels across chunks.
        Never leaks unmodulated non-reporter voice even if ASR is unavailable.
        """
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1, dtype=np.float32)

        if not self.scope_voice or arr.size == 0:
            return LiveAudioChunkResult(
                samples=arr.copy(),
                words_removed=0,
                segments=[],
                speakers_modulated=[],
                sample_rate=sample_rate,
            )

        rep_raw = (
            reporter_voice_embedding
            if reporter_voice_embedding is not None
            else self.reporter_voice_embedding
        )
        reporter_vec: np.ndarray | None = None
        if rep_raw is not None:
            rv = np.asarray(rep_raw, dtype=np.float64).reshape(-1)
            if rv.size == EMBEDDING_DIM and float(np.linalg.norm(rv)) > 1e-8:
                reporter_vec = l2_normalize(rv)

        analysis_16k = (
            arr if sample_rate == ANALYSIS_SAMPLE_RATE else resample_audio(arr, sample_rate, ANALYSIS_SAMPLE_RATE)
        )

        # 1. Diarize current chunk & map turns onto persistent live speakers
        turns = self.diarizer.diarize(analysis_16k, ANALYSIS_SAMPLE_RATE)
        live_assignments: dict[str, SpeakerAssignment] = {}
        for t in turns:
            if t.speaker_raw not in live_assignments:
                emb = t.embedding if t.embedding is not None else self.embedder.extract(analysis_16k, ANALYSIS_SAMPLE_RATE)
                label, is_rep = self._match_live_speaker(emb, reporter_vec)
                sim = cosine_similarity(emb, reporter_vec) if reporter_vec is not None else 0.0
                live_assignments[t.speaker_raw] = SpeakerAssignment(
                    speaker_raw=t.speaker_raw,
                    label=label,
                    is_reporter=is_rep,
                    similarity=sim,
                )

        # 2. ASR + PII detection (gracefully degrade if Whisper unavailable in live minimal mode)
        speech_records: list[SpeechSegmentRecord] = []
        try:
            asr_segments = self.asr.transcribe(analysis_16k, ANALYSIS_SAMPLE_RATE)
            for asr_seg in asr_segments:
                speaker_label, is_rep = match_interval_to_speaker(
                    asr_seg.start_ms, asr_seg.end_ms, turns, live_assignments
                )
                speech_records.extend(
                    self.pii_detector.split_segment_records(
                        segment=asr_seg,
                        speaker=speaker_label,
                        is_reporter=is_rep,
                    )
                )
        except Exception as exc:
            logger.warning("ASR niedostępny w strumieniu na żywo (%s) — modulacja głosu nadal aktywna", exc)

        # 3. Voice modulation with consistent per-stream params
        duration_ms = int(round(len(arr) * 1000.0 / float(sample_rate)))
        mod_turns, mod_assignments = self._ensure_non_reporter_turns(
            turns, live_assignments, speech_records, duration_ms
        )
        modulated, updated_params = self.modulator.modulate_turns(
            arr,
            sample_rate=sample_rate,
            turns=mod_turns,
            assignments=mod_assignments,
            speaker_params_cache=self._live_speaker_params,
        )
        self._live_speaker_params.update(updated_params)

        # 4. 1 kHz -20 dBFS ±100 ms beep replacement
        beep_intervals = [
            (rec.start_ms, rec.end_ms)
            for rec in speech_records
            if rec.action == SpeechAction.BEEP and rec.end_ms > rec.start_ms
        ]
        out_samples = self.beep_replacer.apply(modulated, sample_rate, beep_intervals)

        words_removed = sum(
            max(1, _count_words(rec.text))
            for rec in speech_records
            if rec.action == SpeechAction.BEEP
        )
        modulated_speakers = sorted(
            {
                a.label
                for a in mod_assignments.values()
                if not a.is_reporter
            }
        )

        return LiveAudioChunkResult(
            samples=out_samples,
            words_removed=words_removed,
            segments=speech_records,
            speakers_modulated=modulated_speakers,
            sample_rate=sample_rate,
        )
