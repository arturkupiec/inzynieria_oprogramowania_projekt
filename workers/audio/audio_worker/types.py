"""Domain dataclasses for the ReportersWatch audio anonymization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from shared.enums import PiiType, SpeechAction, TrackSource


@dataclass(frozen=True)
class WordTimestamp:
    """Single word recognized by ASR with millisecond boundaries."""

    word: str
    start_ms: int
    end_ms: int
    probability: float = 1.0
    language: str = "pl"


@dataclass
class AsrSegment:
    """Utterance segment produced by ASR with word-level timestamps."""

    text: str
    start_ms: int
    end_ms: int
    language: str = "pl"
    words: list[WordTimestamp] = field(default_factory=list)


@dataclass(frozen=True)
class PiiMatch:
    """Detected PII entity in transcript text, optionally mapped to audio milliseconds."""

    pii_type: PiiType
    text: str
    start_char: int
    end_char: int
    score: float
    start_ms: int | None = None
    end_ms: int | None = None


@dataclass
class DiarizationTurn:
    """Contiguous speech turn attributed to a raw speaker cluster."""

    speaker_raw: str
    start_ms: int
    end_ms: int
    embedding: np.ndarray | None = None


@dataclass(frozen=True)
class SpeakerAssignment:
    """Mapping from raw cluster ID to consistent pseudonym ('Reporter' or 'Osoba N')."""

    speaker_raw: str
    label: str
    is_reporter: bool
    similarity: float


@dataclass(frozen=True)
class ModulationParams:
    """Irreversible per-speaker, per-task WORLD vocoder modulation parameters."""

    semitones: float
    pitch_factor: float
    formant_factor: float
    speaker_label: str = ""


@dataclass
class SpeechSegmentRecord:
    """Row representation matching the PostgreSQL `speech_segments` table."""

    speaker: str
    start_ms: int
    end_ms: int
    text: str
    pii_type: PiiType | None = None
    action: SpeechAction = SpeechAction.KEEP
    source: TrackSource = TrackSource.AUTO
    is_reporter: bool = False
    segment_id: str | None = None


@dataclass
class AudioProcessResult:
    """Complete result of offline audio anonymization."""

    audio_path: Path | None
    segments: list[SpeechSegmentRecord]
    words_removed: int
    duration_s: float
    processing_s: float
    sample_rate: int
    speaker_map: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LiveAudioChunkResult:
    """Result of streaming audio chunk anonymization for the live RTSP service."""

    samples: np.ndarray
    words_removed: int
    segments: list[SpeechSegmentRecord]
    speakers_modulated: list[str] = field(default_factory=list)
    sample_rate: int = 16000
