"""End-to-end tests for AudioAnonymizerPipeline, editor re-render, live chunk API, and disk cleanup."""

from __future__ import annotations

import base64
import json
import math
import uuid
from pathlib import Path

import numpy as np
import pytest

from shared.enums import PiiType, SpeechAction, TrackSource

from audio_worker.diarization import SpeakerDiarizer, VoiceEmbedder
from audio_worker.media_io import write_wav_mono
from audio_worker.modulation import VoiceModulator
from audio_worker.pii import PiiDetector
from audio_worker.pipeline import AudioAnonymizerPipeline
from audio_worker.types import AsrSegment, SpeechSegmentRecord, WordTimestamp
from tests.conftest import synthesize_voiced_speech
from tests.test_pii import _make_valid_pesel


class _StubAsr:
    def __init__(self, segments: list[AsrSegment] | None = None, fail: bool = False) -> None:
        self._segments = segments or []
        self._fail = fail

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000, language: str | None = None) -> list[AsrSegment]:
        if self._fail:
            raise RuntimeError("Simulated ASR unavailable")
        return list(self._segments)


def test_end_to_end_pipeline_and_editor_rerender() -> None:
    sr = 16000
    embedder = VoiceEmbedder(prefer_speechbrain=False)
    diarizer = SpeakerDiarizer(embedder=embedder, reporter_threshold=0.5)
    modulator = VoiceModulator(use_pyworld=True)
    pii = PiiDetector(use_presidio=False)

    rep_sig = synthesize_voiced_speech(115.0, (480.0, 1400.0, 2450.0), duration_s=2.0, sample_rate=sr, seed=21)
    rep_emb = embedder.extract(rep_sig, sr)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    wit_sig = synthesize_voiced_speech(230.0, (700.0, 2100.0, 3000.0), duration_s=3.0, sample_rate=sr, seed=22)
    audio = np.concatenate([rep_sig, silence, wit_sig])  # 5.5 s total

    pesel = _make_valid_pesel("8804121234")
    asr_segments = [
        AsrSegment(
            text="Dzień dobry proszę podać dane",
            start_ms=100,
            end_ms=1800,
            language="pl",
            words=[
                WordTimestamp("Dzień", 100, 400),
                WordTimestamp("dobry", 420, 800),
                WordTimestamp("proszę", 850, 1150),
                WordTimestamp("podać", 1200, 1500),
                WordTimestamp("dane", 1520, 1800),
            ],
        ),
        AsrSegment(
            text=f"Nazywam się Jan Kowalski PESEL {pesel}",
            start_ms=2700,
            end_ms=5200,
            language="pl",
            words=[
                WordTimestamp("Nazywam", 2700, 3000),
                WordTimestamp("się", 3020, 3200),
                WordTimestamp("Jan", 3300, 3600),
                WordTimestamp("Kowalski", 3620, 4100),
                WordTimestamp("PESEL", 4200, 4500),
                WordTimestamp(pesel, 4550, 5100),
            ],
        ),
    ]

    pipe = AudioAnonymizerPipeline(
        scope_voice=True,
        reporter_voice_embedding=rep_emb,
        asr=_StubAsr(asr_segments),  # type: ignore[arg-type]
        pii_detector=pii,
        embedder=embedder,
        diarizer=diarizer,
        modulator=modulator,
    )

    out, records, meta = pipe.process_waveform(audio, sr)
    assert out.shape == audio.shape
    assert meta["words_removed"] == 3  # "Jan", "Kowalski", <pesel>

    # Reporter region (0..1800 ms) has NO PII and MUST remain bit-for-bit unchanged
    assert np.array_equal(out[: int(1.8 * sr)], audio[: int(1.8 * sr)])

    # PII region (3300..4100 ms -> expanded 3200..4200 ms) replaced with 1 kHz -20 dBFS beep
    pii_slice = out[int(3.35 * sr) : int(4.05 * sr)]
    assert math.isclose(float(np.max(np.abs(pii_slice))), 0.1, abs_tol=2e-3)

    # Verify segments contain both Reporter and Osoba 1
    assert any(r.is_reporter and r.speaker == "Reporter" for r in records)
    assert any(not r.is_reporter and r.speaker == "Osoba 1" and r.pii_type == PiiType.PESEL for r in records)

    # Editor review: flip PERSON_NAME from beep -> keep, and add a manual beep at [200, 600]
    edited_records = []
    for r in records:
        if r.pii_type == PiiType.PERSON_NAME:
            edited_records.append(
                SpeechSegmentRecord(
                    speaker=r.speaker,
                    start_ms=r.start_ms,
                    end_ms=r.end_ms,
                    text=r.text,
                    pii_type=r.pii_type,
                    action=SpeechAction.KEEP,
                    source=r.source,
                    is_reporter=r.is_reporter,
                )
            )
        else:
            edited_records.append(r)
    edited_records.append(
        SpeechSegmentRecord(
            speaker="Reporter",
            start_ms=200,
            end_ms=600,
            text="[wyciszenie ręczne]",
            pii_type=None,
            action=SpeechAction.BEEP,
            source=TrackSource.MANUAL,
            is_reporter=True,
        )
    )

    rerendered, rerender_removed = pipe.render_with_segments(audio, sr, edited_records)
    assert rerendered.shape == audio.shape
    # Manual beep at 200..600 ms is now active (peak ~0.1, 1 kHz)
    manual_slice = rerendered[int(0.25 * sr) : int(0.55 * sr)]
    assert math.isclose(float(np.max(np.abs(manual_slice))), 0.1, abs_tol=2e-3)
    # Un-beeped PERSON_NAME slice (3400..3900 ms) is NO LONGER a pure 0.1 sine beep
    kept_slice = rerendered[int(3.4 * sr) : int(3.9 * sr)]
    spec = np.abs(np.fft.rfft(kept_slice))
    freqs = np.fft.rfftfreq(len(kept_slice), d=1.0 / sr)
    assert abs(float(freqs[int(np.argmax(spec))]) - 1000.0) > 25.0
    assert rerender_removed >= 2


def test_live_chunk_streaming_api_and_asr_failure_safety() -> None:
    sr = 16000
    embedder = VoiceEmbedder(prefer_speechbrain=False)
    pipe = AudioAnonymizerPipeline(
        scope_voice=True,
        asr=_StubAsr(fail=True),  # type: ignore[arg-type]
        pii_detector=PiiDetector(use_presidio=False),
        embedder=embedder,
        diarizer=SpeakerDiarizer(embedder=embedder),
        modulator=VoiceModulator(use_pyworld=True),
    )

    chunk1 = synthesize_voiced_speech(200.0, (650.0, 1950.0, 2900.0), duration_s=1.5, sample_rate=sr, seed=31)
    chunk2 = synthesize_voiced_speech(201.0, (655.0, 1960.0, 2910.0), duration_s=1.5, sample_rate=sr, seed=32)

    res1 = pipe.process_live_chunk(chunk1, sample_rate=sr)
    res2 = pipe.process_live_chunk(chunk2, sample_rate=sr)

    # Even though ASR failed, non-reporter voice MUST STILL be modulated (safety-first!)
    assert res1.samples.shape == chunk1.shape
    assert res2.samples.shape == chunk2.shape
    assert not np.allclose(res1.samples, chunk1, atol=1e-2)
    assert not np.allclose(res2.samples, chunk2, atol=1e-2)
    assert res1.speakers_modulated == ["Osoba 1"]
    assert res2.speakers_modulated == ["Osoba 1"]

    pipe.reset_live_state()
    assert pipe._live_speaker_params == {}


def test_task_impl_encrypted_storage_and_ephemeral_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AES-256-GCM decrypt -> DB encrypted speech_segments -> ephemeral_work_dir cleanup."""
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("cryptography")

    from sqlalchemy import create_engine, text
    from shared.crypto import decrypt_field, encrypt_field, encrypt_stream_to_file, generate_dek, generate_nonce
    from audio_worker import media_io
    from audio_worker.tasks import process_file_impl, render_audio_impl

    # Use WAV output in test when ffmpeg binary is unavailable locally
    monkeypatch.setattr(media_io, "output_audio_extension", lambda _fmt: "wav")
    from audio_worker import tasks as tasks_mod

    monkeypatch.setattr(tasks_mod, "output_audio_extension", lambda _fmt: "wav")

    db_path = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE reporter_profiles (
                    id TEXT PRIMARY KEY,
                    voice_embedding_encrypted BLOB NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY,
                    media_format TEXT,
                    scope_voice BOOLEAN NOT NULL,
                    reporter_id TEXT,
                    status TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL,
                    error_message TEXT,
                    processing_wrapped_key BLOB
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE encrypted_originals (
                    task_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    nonce BLOB NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE speech_segments (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    text_encrypted BLOB NOT NULL,
                    pii_type TEXT NULL,
                    action TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_reporter BOOLEAN NOT NULL
                )
                """
            )
        )

    master_key = b"K" * 32
    task_id = str(uuid.uuid4())
    reporter_id = str(uuid.uuid4())
    sr = 16000

    # Create encrypted original WAV in storage_root/originals/{task_id}.enc
    src_wav = tmp_path / "plain_src.wav"
    sig = synthesize_voiced_speech(220.0, (680.0, 2000.0, 2900.0), duration_s=2.0, sample_rate=sr)
    write_wav_mono(src_wav, sig, sr)

    dek = generate_dek()
    nonce = generate_nonce()
    storage_root = tmp_path / "storage"
    enc_path = storage_root / "originals" / f"{task_id}.enc"
    with open(src_wav, "rb") as f:
        encrypt_stream_to_file(f, enc_path, dek, nonce, task_id)
    src_wav.unlink()

    embedder = VoiceEmbedder(prefer_speechbrain=False)
    rep_sig = synthesize_voiced_speech(110.0, (460.0, 1380.0, 2400.0), duration_s=2.0, sample_rate=sr)
    rep_emb = embedder.extract(rep_sig, sr).tolist()
    enc_rep_emb = encrypt_field(json.dumps(rep_emb).encode("utf-8"), master_key, aad=b"rw-field")

    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO reporter_profiles (id, voice_embedding_encrypted) VALUES (:id, :emb)"),
            {"id": reporter_id, "emb": enc_rep_emb},
        )
        conn.execute(
            text(
                """
                INSERT INTO tasks (id, media_format, scope_voice, reporter_id, status, progress_pct)
                VALUES (:id, 'wav', 1, :rid, 'queued', 0)
                """
            ),
            {"id": task_id, "rid": reporter_id},
        )
        conn.execute(
            text("INSERT INTO encrypted_originals (task_id, path, nonce) VALUES (:tid, :path, :nonce)"),
            {"tid": task_id, "path": str(enc_path), "nonce": nonce},
        )

    pesel = _make_valid_pesel("9001011234")
    stub_pipe = AudioAnonymizerPipeline(
        scope_voice=True,
        asr=_StubAsr(
            [
                AsrSegment(
                    text=f"Mój PESEL {pesel}",
                    start_ms=100,
                    end_ms=1800,
                    language="pl",
                    words=[
                        WordTimestamp("Mój", 100, 400),
                        WordTimestamp("PESEL", 450, 900),
                        WordTimestamp(pesel, 950, 1750),
                    ],
                )
            ]
        ),  # type: ignore[arg-type]
        pii_detector=PiiDetector(use_presidio=False),
        embedder=embedder,
        diarizer=SpeakerDiarizer(embedder=embedder),
        modulator=VoiceModulator(use_pyworld=True),
    )

    dek_b64 = base64.b64encode(dek).decode("ascii")
    res = process_file_impl(
        task_id,
        dek_b64,
        engine=engine,
        pipeline=stub_pipe,
        storage_root=storage_root,
        master_key=master_key,
    )

    assert res["task_id"] == task_id
    assert res["words_removed"] == 1
    assert Path(res["audio_path"]).exists()

    # Scratch ephemeral work directories MUST be completely wiped (no decrypted input.wav left behind)
    work_entries = list((storage_root / "work").iterdir())
    assert [p.name for p in work_entries] == [task_id]
    assert list((storage_root / "work" / task_id).glob("input.*")) == []

    # Speech segments in DB are encrypted with AES-256-GCM and decrypt back cleanly
    with engine.connect() as conn:
        task_row = conn.execute(
            text("SELECT status, progress_pct FROM tasks WHERE id = :tid"),
            {"tid": task_id},
        ).mappings().one()
        rows = conn.execute(
            text("SELECT text_encrypted, pii_type, action FROM speech_segments WHERE task_id = :tid ORDER BY start_ms"),
            {"tid": task_id},
        ).mappings().all()
    assert task_row["status"] == "processing"
    assert task_row["progress_pct"] == 95
    assert len(rows) == 2
    decrypted_texts = [decrypt_field(bytes(r["text_encrypted"]), master_key, aad=b"rw-field").decode("utf-8") for r in rows]
    assert pesel in decrypted_texts[1]
    assert rows[1]["pii_type"] == "pesel"
    assert rows[1]["action"] == "beep"

    # Run post-review render_audio_impl
    render_res = render_audio_impl(
        task_id,
        dek_b64,
        engine=engine,
        pipeline=stub_pipe,
        storage_root=storage_root,
        master_key=master_key,
    )
    assert render_res["task_id"] == task_id
    assert Path(render_res["audio_path"]).exists()
    assert [p.name for p in (storage_root / "work").iterdir()] == [task_id]


def test_process_file_video_format_does_not_pin_progress_at_95(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """For video tasks, audio_worker must not jump progress_pct to 95% while video_worker runs."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("cryptography")

    from sqlalchemy import create_engine, text
    from shared.crypto import encrypt_stream_to_file, generate_dek, generate_nonce
    from audio_worker import tasks as audio_tasks
    from audio_worker.tasks import process_file_impl

    db_path = tmp_path / "audio_video_progress.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE reporter_profiles (
                    id TEXT PRIMARY KEY,
                    voice_embedding_encrypted BLOB NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY,
                    media_format TEXT,
                    scope_voice BOOLEAN NOT NULL,
                    reporter_id TEXT,
                    status TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL,
                    error_message TEXT,
                    processing_wrapped_key BLOB
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE encrypted_originals (
                    task_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    nonce BLOB NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE speech_segments (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    text_encrypted BLOB NOT NULL,
                    pii_type TEXT NULL,
                    action TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_reporter BOOLEAN NOT NULL
                )
                """
            )
        )

    master_key = b"K" * 32
    task_id = str(uuid.uuid4())
    sr = 16000
    sig = synthesize_voiced_speech(200.0, (650.0, 1950.0, 2900.0), duration_s=1.0, sample_rate=sr)

    src_wav = tmp_path / "plain_src.wav"
    write_wav_mono(src_wav, sig, sr)

    dek = generate_dek()
    nonce = generate_nonce()
    storage_root = tmp_path / "storage"
    enc_path = storage_root / "originals" / f"{task_id}.enc"
    with open(src_wav, "rb") as f:
        encrypt_stream_to_file(f, enc_path, dek, nonce, task_id)
    src_wav.unlink()

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO tasks (id, media_format, scope_voice, reporter_id, status, progress_pct)
                VALUES (:id, 'mp4', 1, NULL, 'queued', 0)
                """
            ),
            {"id": task_id},
        )
        conn.execute(
            text("INSERT INTO encrypted_originals (task_id, path, nonce) VALUES (:tid, :path, :nonce)"),
            {"tid": task_id, "path": str(enc_path), "nonce": nonce},
        )

    # Stub media I/O so the test runs without ffmpeg/mp4 muxing
    monkeypatch.setattr(audio_tasks, "has_audio_stream", lambda _p: True)
    monkeypatch.setattr(audio_tasks, "decode_audio_to_pcm", lambda _p, target_sr=None, work_dir=None: (sig, sr))
    monkeypatch.setattr(
        audio_tasks,
        "encode_audio_output",
        lambda _samples, sample_rate, output_path, media_format, work_dir=None: output_path.write_bytes(b"m4a"),
    )

    embedder = VoiceEmbedder(prefer_speechbrain=False)
    stub_pipe = AudioAnonymizerPipeline(
        scope_voice=True,
        asr=_StubAsr([]),  # type: ignore[arg-type]
        pii_detector=PiiDetector(use_presidio=False),
        embedder=embedder,
        diarizer=SpeakerDiarizer(embedder=embedder),
        modulator=VoiceModulator(use_pyworld=True),
    )

    dek_b64 = base64.b64encode(dek).decode("ascii")
    process_file_impl(
        task_id,
        dek_b64,
        engine=engine,
        pipeline=stub_pipe,
        storage_root=storage_root,
        master_key=master_key,
    )

    with engine.connect() as conn:
        task_row = conn.execute(
            text("SELECT status, progress_pct FROM tasks WHERE id = :tid"),
            {"tid": task_id},
        ).mappings().one()
    assert task_row["status"] == "processing"
    assert task_row["progress_pct"] == 5
