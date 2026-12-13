"""Unit tests for 192-dim voice embeddings, >=30s validation, diarization, and reporter matching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio_worker.diarization import (
    EMBEDDING_DIM,
    SpeakerDiarizer,
    VoiceEmbedder,
    cosine_similarity,
    extract_voice_embedding_from_file,
)
from audio_worker.media_io import write_wav_mono
from tests.conftest import synthesize_voiced_speech


def test_extract_voice_embedding_validates_30s_minimum(tmp_path: Path) -> None:
    sr = 16000
    short_wav = tmp_path / "short_10s.wav"
    long_wav = tmp_path / "reporter_32s.wav"

    short_sig = synthesize_voiced_speech(125.0, (510.0, 1480.0, 2520.0), duration_s=10.0, sample_rate=sr)
    write_wav_mono(short_wav, short_sig, sr)

    embedder = VoiceEmbedder(prefer_speechbrain=False)
    with pytest.raises(ValueError, match="za krótka"):
        extract_voice_embedding_from_file(short_wav, embedder=embedder)

    long_sig = synthesize_voiced_speech(125.0, (510.0, 1480.0, 2520.0), duration_s=32.0, sample_rate=sr)
    write_wav_mono(long_wav, long_sig, sr)

    res = extract_voice_embedding_from_file(long_wav, embedder=embedder)
    assert res["duration_s"] >= 30.0
    assert isinstance(res["embedding"], list)
    assert len(res["embedding"]) == EMBEDDING_DIM
    norm = float(np.linalg.norm(np.array(res["embedding"], dtype=np.float64)))
    assert abs(norm - 1.0) < 1e-4


def test_diarization_separates_reporter_and_anonymous_speakers() -> None:
    sr = 16000
    embedder = VoiceEmbedder(prefer_speechbrain=False)
    diarizer = SpeakerDiarizer(embedder=embedder, reporter_threshold=0.5, cluster_threshold=0.35)

    # Reporter reference sample (low male voice)
    rep_ref = synthesize_voiced_speech(115.0, (480.0, 1400.0, 2450.0), duration_s=3.0, sample_rate=sr, seed=1)
    rep_emb = embedder.extract(rep_ref, sr)

    # Conversation: Reporter (2.5s) -> silence (0.6s) -> Witness (2.5s, high female voice)
    rep_turn = synthesize_voiced_speech(116.0, (485.0, 1410.0, 2460.0), duration_s=2.5, sample_rate=sr, seed=2)
    silence = np.zeros(int(0.6 * sr), dtype=np.float32)
    witness_turn = synthesize_voiced_speech(235.0, (720.0, 2150.0, 3050.0), duration_s=2.5, sample_rate=sr, seed=3)

    mix = np.concatenate([rep_turn, silence, witness_turn])
    turns = diarizer.diarize(mix, sr)
    assignments = diarizer.assign_speakers(turns, reporter_voice_embedding=rep_emb)

    labels = {a.label for a in assignments.values()}
    assert "Reporter" in labels
    assert "Osoba 1" in labels

    # Verify reporter vs witness similarity gap
    assert cosine_similarity(embedder.extract(rep_turn, sr), rep_emb) >= 0.8
    assert cosine_similarity(embedder.extract(witness_turn, sr), rep_emb) < 0.5
