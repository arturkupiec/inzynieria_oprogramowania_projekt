"""ReportersWatch audio anonymization worker package."""

from audio_worker.asr import AsrTranscriber
from audio_worker.beep import (
    BEEP_AMPLITUDE,
    BEEP_FREQ_HZ,
    BEEP_LEVEL_DBFS,
    BEEP_MARGIN_MS,
    BeepReplacer,
    generate_beep_signal,
    replace_intervals_with_beep,
)
from audio_worker.diarization import (
    EMBEDDING_DIM,
    MIN_REPORTER_VOICE_DURATION_S,
    SpeakerDiarizer,
    VoiceEmbedder,
    compute_acoustic_embedding_192,
    cosine_similarity,
    extract_voice_embedding_from_file,
)
from audio_worker.modulation import (
    MAX_SEMITONES,
    MIN_SEMITONES,
    VoiceModulator,
    sample_modulation_params,
)
from audio_worker.pii import PiiDetector, validate_iban_nrb, validate_pesel, validate_polish_id_card
from audio_worker.pipeline import AudioAnonymizerPipeline
from audio_worker.types import (
    AsrSegment,
    AudioProcessResult,
    DiarizationTurn,
    LiveAudioChunkResult,
    ModulationParams,
    PiiMatch,
    SpeakerAssignment,
    SpeechSegmentRecord,
    WordTimestamp,
)

__all__ = [
    "AsrSegment",
    "AsrTranscriber",
    "AudioAnonymizerPipeline",
    "AudioProcessResult",
    "BEEP_AMPLITUDE",
    "BEEP_FREQ_HZ",
    "BEEP_LEVEL_DBFS",
    "BEEP_MARGIN_MS",
    "BeepReplacer",
    "DiarizationTurn",
    "EMBEDDING_DIM",
    "LiveAudioChunkResult",
    "MAX_SEMITONES",
    "MIN_REPORTER_VOICE_DURATION_S",
    "MIN_SEMITONES",
    "ModulationParams",
    "PiiDetector",
    "PiiMatch",
    "SpeakerAssignment",
    "SpeakerDiarizer",
    "SpeechSegmentRecord",
    "VoiceEmbedder",
    "VoiceModulator",
    "WordTimestamp",
    "compute_acoustic_embedding_192",
    "cosine_similarity",
    "extract_voice_embedding_from_file",
    "generate_beep_signal",
    "replace_intervals_with_beep",
    "sample_modulation_params",
    "validate_iban_nrb",
    "validate_pesel",
    "validate_polish_id_card",
]
