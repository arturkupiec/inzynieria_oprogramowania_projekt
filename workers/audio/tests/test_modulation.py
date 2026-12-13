"""
Unit tests for irreversible voice modulation (`pyworld` WORLD vocoder, MIT)
and Test T-10 / NF-06 speaker-verification resistance.
"""

from __future__ import annotations

import numpy as np

from audio_worker.diarization import VoiceEmbedder, cosine_similarity
from audio_worker.modulation import (
    MAX_SEMITONES,
    MIN_SEMITONES,
    VoiceModulator,
    sample_modulation_params,
)
from audio_worker.types import DiarizationTurn, SpeakerAssignment
from tests.conftest import synthesize_voiced_speech


def test_sample_modulation_params_bounds_and_randomness() -> None:
    params = [sample_modulation_params(speaker_label=f"Osoba {i}") for i in range(40)]
    for p in params:
        assert MIN_SEMITONES <= abs(p.semitones) <= MAX_SEMITONES
        assert p.formant_factor <= 0.86 or p.formant_factor >= 1.16

    # Both upward and downward shifts occur randomly
    assert any(p.semitones > 0 for p in params)
    assert any(p.semitones < 0 for p in params)
    # Distinct random values across draws (per speaker / per task irreversibility)
    assert len({round(p.semitones, 3) for p in params}) > 15
    assert len({round(p.formant_factor, 3) for p in params}) > 15


def test_modulation_preserves_length_and_t10_low_speaker_similarity() -> None:
    """
    Test T-10 / NF-06:
      - Original voice vs same speaker different segment -> HIGH cosine similarity
      - Original voice vs modulated voice (3-5 semitones + formant shift) -> LOW similarity
        with false-accept match rate <= 5% at the verification threshold (0.5)
    """
    sr = 16000
    embedder = VoiceEmbedder(prefer_speechbrain=False)
    modulator = VoiceModulator(use_pyworld=True)

    # Sanity check: same speaker across 2 different utterances matches strongly
    spk_a1 = synthesize_voiced_speech(130.0, (520.0, 1550.0, 2550.0), duration_s=2.0, sample_rate=sr, seed=1)
    spk_a2 = synthesize_voiced_speech(131.0, (525.0, 1540.0, 2560.0), duration_s=2.0, sample_rate=sr, seed=2)
    emb_a1 = embedder.extract(spk_a1, sr)
    emb_a2 = embedder.extract(spk_a2, sr)
    same_speaker_sim = cosine_similarity(emb_a1, emb_a2)
    assert same_speaker_sim >= 0.85, f"Ten sam mówca powinien mieć wysokie podobieństwo, otrzymano {same_speaker_sim}"

    # T-10 battery: 20 speakers with diverse F0 and formants
    threshold = 0.5
    matched_pairs = 0
    similarities: list[float] = []
    n_trials = 20

    for i in range(n_trials):
        f0 = 105.0 + i * 7.5
        formants = (450.0 + (i % 5) * 55.0, 1350.0 + (i % 4) * 180.0, 2400.0 + (i % 3) * 180.0)
        orig = synthesize_voiced_speech(f0, formants, duration_s=1.5, sample_rate=sr, seed=100 + i)
        mod, used = modulator.modulate(orig, sample_rate=sr)

        assert mod.shape == orig.shape
        assert MIN_SEMITONES <= abs(used.semitones) <= MAX_SEMITONES
        assert not np.allclose(mod, orig, atol=1e-2)

        sim = cosine_similarity(embedder.extract(orig, sr), embedder.extract(mod, sr))
        similarities.append(sim)
        if sim >= threshold:
            matched_pairs += 1

    match_rate = matched_pairs / float(n_trials)
    assert match_rate <= 0.05, (
        f"T-10/NF-06 nieudany: odsetek dopasowań po modulacji = {match_rate:.1%} "
        f"(limit <= 5%), podobieństwa={similarities}"
    )


def test_modulate_turns_keeps_reporter_untouched_and_uses_distinct_speaker_params() -> None:
    sr = 16000
    rep = synthesize_voiced_speech(120.0, (500.0, 1450.0, 2500.0), duration_s=1.5, sample_rate=sr, seed=10)
    w1 = synthesize_voiced_speech(215.0, (680.0, 2050.0, 2950.0), duration_s=1.5, sample_rate=sr, seed=11)
    w2 = synthesize_voiced_speech(165.0, (580.0, 1750.0, 2700.0), duration_s=1.5, sample_rate=sr, seed=12)
    full = np.concatenate([rep, w1, w2])

    turns = [
        DiarizationTurn("C1", 0, 1500),
        DiarizationTurn("C2", 1500, 3000),
        DiarizationTurn("C3", 3000, 4500),
    ]
    assignments = {
        "C1": SpeakerAssignment("C1", "Reporter", is_reporter=True, similarity=0.95),
        "C2": SpeakerAssignment("C2", "Osoba 1", is_reporter=False, similarity=0.10),
        "C3": SpeakerAssignment("C3", "Osoba 2", is_reporter=False, similarity=0.12),
    }

    modulator = VoiceModulator(use_pyworld=True)
    out, params_map = modulator.modulate_turns(full, sr, turns, assignments)

    assert out.shape == full.shape
    # Reporter segment (0..1500 ms) is 100% untouched!
    assert np.array_equal(out[: len(rep)], rep)
    # Non-reporter segments are modulated and get separate entries in params_map
    assert "Reporter" not in params_map
    assert "Osoba 1" in params_map and "Osoba 2" in params_map
    assert params_map["Osoba 1"] != params_map["Osoba 2"]
    assert not np.allclose(out[len(rep) : len(rep) + len(w1)], w1, atol=1e-2)
    assert not np.allclose(out[len(rep) + len(w1) :], w2, atol=1e-2)
