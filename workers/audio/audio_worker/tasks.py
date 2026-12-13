"""
Celery tasks for ReportersWatch audio anonymization (`queue="audio"`):
  - `audio.process_file(task_id, dek_b64)`
  - `audio.render_audio(task_id, dek_b64)`
  - `audio.extract_voice_embedding(audio_path)`

Disk safety (NF-11):
  - Decrypted originals and intermediate WAVs live strictly inside
    `shared.storage.ephemeral_work_dir(...)` and are cryptographically wiped
    in `finally:` even on error.
"""

from __future__ import annotations

import base64
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from shared.config import get_settings
from shared.crypto import decrypt_file_to_path
from shared.storage import ephemeral_work_dir, original_file_path, work_dir_path

from audio_worker.celery_app import celery_app
from audio_worker.db import (
    create_db_engine,
    load_speech_segments,
    load_task_audio_context,
    mark_task_error,
    save_auto_speech_segments,
    update_task_progress,
)
from audio_worker.diarization import extract_voice_embedding_from_file
from audio_worker.media_io import (
    decode_audio_to_pcm,
    encode_audio_output,
    has_audio_stream,
    output_audio_extension,
)
from audio_worker.pipeline import AudioAnonymizerPipeline

logger = logging.getLogger(__name__)

_AUDIO_ONLY_FORMATS = frozenset({"mp3", "wav", "m4a", "aac", "ogg", "flac"})


def _decode_dek(dek_b64: str) -> bytes:
    dek = base64.b64decode(dek_b64.encode("ascii"))
    if len(dek) != 32:
        raise ValueError("Nieprawidłowa długość klucza DEK (wymagane 32 bajty)")
    return dek


def _resolve_encrypted_original(task_id: str, db_path: str) -> Path:
    candidate = Path(db_path)
    if candidate.exists():
        return candidate
    fallback = original_file_path(task_id)
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Brak zaszyfrowanego pliku źródłowego dla zadania {task_id}")


def process_file_impl(
    task_id: str,
    dek_b64: str,
    *,
    engine: Any | None = None,
    pipeline: AudioAnonymizerPipeline | None = None,
    storage_root: Path | None = None,
    master_key: bytes | None = None,
) -> dict[str, Any]:
    """Testable core implementation of `audio.process_file`."""
    t0 = time.monotonic()
    settings = get_settings()
    key = master_key or settings.server_master_key
    root = storage_root or settings.storage_root
    db_engine = engine or create_db_engine()
    dek = _decode_dek(dek_b64)

    ctx = load_task_audio_context(db_engine, task_id, master_key=key)
    enc_path = _resolve_encrypted_original(task_id, ctx.original_path)
    ext = ctx.media_format.strip().lower().lstrip(".") or "mp4"
    is_audio_only = ext in _AUDIO_ONLY_FORMATS
    out_ext = output_audio_extension(ext)

    out_dir = work_dir_path(task_id, root=root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_audio_path = out_dir / f"audio_anon.{out_ext}"

    # Task-scoped ephemeral scratch dir: decrypted original & intermediate PCM
    # are securely wiped in `finally:` without racing with parallel video worker.
    scratch_key = f"{task_id}_audio_{uuid.uuid4().hex[:8]}"
    # For video files, video.process_file runs in parallel and owns the 5..90% bar;
    # audio_worker only transitions queued -> processing so it never pins UI at 95%.
    update_task_progress(db_engine, task_id, 15 if is_audio_only else 5, set_processing=True)

    try:
        with ephemeral_work_dir(scratch_key, root=root) as scratch_dir:
            input_path = scratch_dir / f"input.{ext}"
            decrypt_file_to_path(enc_path, input_path, dek, ctx.nonce, task_id)

            if not has_audio_stream(input_path):
                save_auto_speech_segments(db_engine, task_id, [], master_key=key)
                elapsed = round(time.monotonic() - t0, 3)
                return {
                    "task_id": task_id,
                    "audio_path": "",
                    "words_removed": 0,
                    "processing_s": elapsed,
                }

            samples, sr = decode_audio_to_pcm(input_path, target_sr=None, work_dir=scratch_dir)
            if is_audio_only:
                update_task_progress(db_engine, task_id, 40)

            pipe = pipeline or AudioAnonymizerPipeline(
                scope_voice=ctx.scope_voice,
                reporter_voice_embedding=ctx.reporter_voice_embedding,
            )
            anonymized, speech_records, meta = pipe.process_waveform(
                samples,
                sample_rate=sr,
                reporter_voice_embedding=ctx.reporter_voice_embedding,
                scope_voice=ctx.scope_voice,
            )
            if is_audio_only:
                update_task_progress(db_engine, task_id, 80)

            save_auto_speech_segments(db_engine, task_id, speech_records, master_key=key)
            encode_audio_output(
                anonymized,
                sample_rate=sr,
                output_path=out_audio_path,
                media_format=ext,
                work_dir=scratch_dir,
            )
            if is_audio_only:
                update_task_progress(db_engine, task_id, 95)

        elapsed = round(time.monotonic() - t0, 3)
        return {
            "task_id": task_id,
            "audio_path": str(out_audio_path.resolve()),
            "words_removed": int(meta.get("words_removed", 0)),
            "processing_s": elapsed,
        }
    except Exception as exc:
        out_audio_path.unlink(missing_ok=True)
        mark_task_error(db_engine, task_id, f"Błąd przetwarzania audio: {exc}")
        raise


def render_audio_impl(
    task_id: str,
    dek_b64: str,
    *,
    engine: Any | None = None,
    pipeline: AudioAnonymizerPipeline | None = None,
    storage_root: Path | None = None,
    master_key: bytes | None = None,
) -> dict[str, Any]:
    """Testable core implementation of `audio.render_audio` (post-review render)."""
    t0 = time.monotonic()
    settings = get_settings()
    key = master_key or settings.server_master_key
    root = storage_root or settings.storage_root
    db_engine = engine or create_db_engine()
    dek = _decode_dek(dek_b64)

    ctx = load_task_audio_context(db_engine, task_id, master_key=key)
    enc_path = _resolve_encrypted_original(task_id, ctx.original_path)
    segments = load_speech_segments(db_engine, task_id, master_key=key)

    ext = ctx.media_format.strip().lower().lstrip(".") or "mp4"
    out_ext = output_audio_extension(ext)

    out_dir = work_dir_path(task_id, root=root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_audio_path = out_dir / f"audio_final.{out_ext}"

    scratch_key = f"{task_id}_audio_render_{uuid.uuid4().hex[:8]}"

    try:
        with ephemeral_work_dir(scratch_key, root=root) as scratch_dir:
            input_path = scratch_dir / f"input.{ext}"
            decrypt_file_to_path(enc_path, input_path, dek, ctx.nonce, task_id)

            if not has_audio_stream(input_path):
                return {
                    "task_id": task_id,
                    "audio_path": "",
                    "words_removed": 0,
                    "processing_s": round(time.monotonic() - t0, 3),
                }

            samples, sr = decode_audio_to_pcm(input_path, target_sr=None, work_dir=scratch_dir)

            pipe = pipeline or AudioAnonymizerPipeline(
                scope_voice=ctx.scope_voice,
                reporter_voice_embedding=ctx.reporter_voice_embedding,
            )
            rendered, words_removed = pipe.render_with_segments(
                samples,
                sample_rate=sr,
                segments=segments,
                reporter_voice_embedding=ctx.reporter_voice_embedding,
                scope_voice=ctx.scope_voice,
            )

            encode_audio_output(
                rendered,
                sample_rate=sr,
                output_path=out_audio_path,
                media_format=ext,
                work_dir=scratch_dir,
            )

        elapsed = round(time.monotonic() - t0, 3)
        return {
            "task_id": task_id,
            "audio_path": str(out_audio_path.resolve()),
            "words_removed": int(words_removed),
            "processing_s": elapsed,
        }
    except Exception as exc:
        out_audio_path.unlink(missing_ok=True)
        mark_task_error(db_engine, task_id, f"Błąd renderowania końcowego audio: {exc}")
        raise


@celery_app.task(name="audio.process_file", queue="audio", bind=True)
def process_file(self: Any, task_id: str, dek_b64: str) -> dict[str, Any]:
    """Celery task: decrypt, transcribe, detect PII, diarize, modulate, beep, and save segments."""
    logger.info("Uruchamiam audio.process_file dla task_id=%s", task_id)
    return process_file_impl(task_id, dek_b64)


@celery_app.task(name="audio.render_audio", queue="audio", bind=True)
def render_audio(self: Any, task_id: str, dek_b64: str) -> dict[str, Any]:
    """Celery task: render final audio respecting editor keep/beep corrections."""
    logger.info("Uruchamiam audio.render_audio dla task_id=%s", task_id)
    return render_audio_impl(task_id, dek_b64)


@celery_app.task(name="audio.extract_voice_embedding", queue="audio")
def extract_voice_embedding(audio_path: str) -> dict[str, Any]:
    """
    Celery task: validate reporter voice sample (>= 30.0 s) and return
    `{"embedding": list[float] (len 192), "duration_s": float}`.
    """
    logger.info("Uruchamiam audio.extract_voice_embedding dla %s", audio_path)
    return extract_voice_embedding_from_file(audio_path)
