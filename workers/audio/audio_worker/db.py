"""PostgreSQL database access layer for audio-worker matching docs/contracts/schema.sql."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from shared.config import get_settings
from shared.crypto import decrypt_field, encrypt_field
from shared.enums import PiiType, SpeechAction, TrackSource

from audio_worker.types import SpeechSegmentRecord

logger = logging.getLogger(__name__)


@dataclass
class TaskAudioContext:
    """Loaded task, encrypted original metadata, and optional reporter voice embedding."""

    task_id: str
    media_format: str
    scope_voice: bool
    reporter_id: str | None
    original_path: str
    nonce: bytes
    reporter_voice_embedding: list[float] | None


def create_db_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    return create_engine(url, pool_pre_ping=True, future=True)


def _deserialize_voice_embedding(blob: bytes, master_key: bytes) -> list[float]:
    raw = decrypt_field(blob, master_key, aad=b"rw-field")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, list):
        raise ValueError("Nieprawidłowy format odszyfrowanego wektora głosu reportera")
    return [float(x) for x in parsed]


def load_task_audio_context(
    engine: Engine,
    task_id: str,
    master_key: bytes | None = None,
) -> TaskAudioContext:
    """Load task configuration, encrypted original info, and reporter embedding from DB."""
    key = master_key or get_settings().server_master_key

    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT
                    CAST(t.id AS TEXT) AS task_id,
                    COALESCE(t.media_format, 'mp4') AS media_format,
                    t.scope_voice AS scope_voice,
                    CAST(t.reporter_id AS TEXT) AS reporter_id,
                    eo.path AS original_path,
                    eo.nonce AS nonce,
                    rp.voice_embedding_encrypted AS voice_embedding_encrypted
                FROM tasks t
                JOIN encrypted_originals eo ON eo.task_id = t.id
                LEFT JOIN reporter_profiles rp ON rp.id = t.reporter_id
                WHERE t.id = :task_id
                """
            ),
            {"task_id": task_id},
        ).mappings().first()

    if row is None:
        raise ValueError(f"Nie znaleziono zadania lub zaszyfrowanego oryginału dla task_id={task_id}")

    reporter_emb: list[float] | None = None
    enc_emb = row["voice_embedding_encrypted"]
    if enc_emb is not None:
        reporter_emb = _deserialize_voice_embedding(bytes(enc_emb), key)

    return TaskAudioContext(
        task_id=str(row["task_id"]),
        media_format=str(row["media_format"]),
        scope_voice=bool(row["scope_voice"]),
        reporter_id=str(row["reporter_id"]) if row["reporter_id"] is not None else None,
        original_path=str(row["original_path"]),
        nonce=bytes(row["nonce"]),
        reporter_voice_embedding=reporter_emb,
    )


def update_task_progress(
    engine: Engine,
    task_id: str,
    progress_pct: int,
    *,
    set_processing: bool = False,
) -> None:
    """Safely advance task progress without overwriting terminal statuses."""
    clamped = max(0, min(100, int(progress_pct)))
    with engine.begin() as conn:
        if set_processing:
            conn.execute(
                text(
                    """
                    UPDATE tasks
                    SET status = CASE WHEN status = 'queued' THEN 'processing' ELSE status END,
                        progress_pct = CASE WHEN progress_pct < :progress_pct THEN :progress_pct ELSE progress_pct END
                    WHERE id = :task_id
                    """
                ),
                {"task_id": task_id, "progress_pct": clamped},
            )
        else:
            conn.execute(
                text(
                    """
                    UPDATE tasks
                    SET progress_pct = CASE WHEN progress_pct < :progress_pct THEN :progress_pct ELSE progress_pct END
                    WHERE id = :task_id
                    """
                ),
                {"task_id": task_id, "progress_pct": clamped},
            )


def mark_task_error(engine: Engine, task_id: str, error_message: str) -> None:
    """Record a Polish error message if the worker fails."""
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE tasks
                    SET status = 'failed',
                        error_message = :error_message,
                        processing_wrapped_key = NULL
                    WHERE id = :task_id
                    """
                ),
                {"task_id": task_id, "error_message": error_message[:2000]},
            )
    except Exception as exc:
        logger.warning("Nie udało się zapisać błędu zadania %s w DB: %s", task_id, exc)


def save_auto_speech_segments(
    engine: Engine,
    task_id: str,
    segments: list[SpeechSegmentRecord],
    master_key: bytes | None = None,
) -> int:
    """
    Replace auto-generated `speech_segments` for `task_id` (preserving any manual entries)
    with AES-256-GCM encrypted `text_encrypted` via `shared.crypto.encrypt_field`.
    """
    key = master_key or get_settings().server_master_key
    is_pg = engine.dialect.name == "postgresql"

    with engine.begin() as conn:
        if is_pg:
            conn.execute(
                text(
                    "DELETE FROM speech_segments WHERE task_id = :task_id AND source = CAST('auto' AS track_source)"
                ),
                {"task_id": task_id},
            )
        else:
            conn.execute(
                text("DELETE FROM speech_segments WHERE task_id = :task_id AND source = 'auto'"),
                {"task_id": task_id},
            )

        if not segments:
            return 0

        if is_pg:
            insert_sql = text(
                """
                INSERT INTO speech_segments (
                    id, task_id, speaker, start_ms, end_ms,
                    text_encrypted, pii_type, action, source, is_reporter
                ) VALUES (
                    :id, :task_id, :speaker, :start_ms, :end_ms,
                    :text_encrypted,
                    CAST(:pii_type AS pii_type),
                    CAST(:action AS speech_action),
                    CAST(:source AS track_source),
                    :is_reporter
                )
                """
            )
        else:
            insert_sql = text(
                """
                INSERT INTO speech_segments (
                    id, task_id, speaker, start_ms, end_ms,
                    text_encrypted, pii_type, action, source, is_reporter
                ) VALUES (
                    :id, :task_id, :speaker, :start_ms, :end_ms,
                    :text_encrypted, :pii_type, :action, :source, :is_reporter
                )
                """
            )

        rows: list[dict[str, Any]] = []
        for seg in segments:
            enc_text = encrypt_field(seg.text.encode("utf-8"), key, aad=b"rw-field")
            rows.append(
                {
                    "id": seg.segment_id or str(uuid.uuid4()),
                    "task_id": task_id,
                    "speaker": seg.speaker[:64],
                    "start_ms": max(0, int(seg.start_ms)),
                    "end_ms": max(int(seg.start_ms), int(seg.end_ms)),
                    "text_encrypted": enc_text,
                    "pii_type": seg.pii_type.value if seg.pii_type is not None else None,
                    "action": seg.action.value,
                    "source": seg.source.value,
                    "is_reporter": bool(seg.is_reporter),
                }
            )

        conn.execute(insert_sql, rows)
    return len(rows)


def load_speech_segments(
    engine: Engine,
    task_id: str,
    master_key: bytes | None = None,
) -> list[SpeechSegmentRecord]:
    """Load all `speech_segments` (auto + manual editor corrections) and decrypt `text_encrypted`."""
    key = master_key or get_settings().server_master_key

    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT
                    id,
                    speaker,
                    start_ms,
                    end_ms,
                    text_encrypted,
                    pii_type,
                    action,
                    source,
                    is_reporter
                FROM speech_segments
                WHERE task_id = :task_id
                ORDER BY start_ms ASC, end_ms ASC
                """
            ),
            {"task_id": task_id},
        ).mappings().all()

    result: list[SpeechSegmentRecord] = []
    for r in rows:
        raw_blob = bytes(r["text_encrypted"])
        try:
            decrypted_text = decrypt_field(raw_blob, key, aad=b"rw-field").decode("utf-8")
        except Exception:
            decrypted_text = ""
        pii_val = r["pii_type"]
        result.append(
            SpeechSegmentRecord(
                segment_id=str(r["id"]),
                speaker=str(r["speaker"]),
                start_ms=int(r["start_ms"]),
                end_ms=int(r["end_ms"]),
                text=decrypted_text,
                pii_type=PiiType(str(pii_val)) if pii_val is not None else None,
                action=SpeechAction(str(r["action"])),
                source=TrackSource(str(r["source"])),
                is_reporter=bool(r["is_reporter"]),
            )
        )
    return result
