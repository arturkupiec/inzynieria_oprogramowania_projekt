"""Backend Celery tasks: preview finalization, approval pipeline, failure handling, retention sweep."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from celery import chain, signature
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.celery_app import celery_app
from app.db import get_session_factory
from app.models import EncryptedOriginal, SpeechSegment, Task, TaskStats, Track
from shared.config import get_settings
from shared.crypto import secure_delete_file, unwrap_dek
from shared.enums import AuditAction, TaskStatus
from shared.storage import ensure_storage_dirs, output_file_path, preview_file_path, work_dir_path


def _cleanup_work_dir(task_id: str, storage_root: Path | None = None) -> None:
    d = work_dir_path(task_id, root=storage_root)
    if not d.exists():
        return
    for item in d.rglob("*"):
        if item.is_file():
            try:
                secure_delete_file(item)
            except Exception:
                item.unlink(missing_ok=True)
    shutil.rmtree(d, ignore_errors=True)


def _mux_preview_files(
    video_path: str | None,
    audio_path: str | None,
    dest_path: Path,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    v_exists = bool(video_path and Path(video_path).is_file())
    a_exists = bool(audio_path and Path(audio_path).is_file())

    if v_exists and a_exists:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-map_metadata",
                "-1",
                "-movflags",
                "+faststart",
                str(dest_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and dest_path.is_file():
                return
        # Fallback if ffmpeg unavailable or audio copy failed
        shutil.copy2(str(video_path), str(dest_path))
        return

    if v_exists:
        shutil.copy2(str(video_path), str(dest_path))
        return
    if a_exists:
        shutil.copy2(str(audio_path), str(dest_path))
        return


def finalize_task_approval(
    db: Session,
    task_id: str | uuid.UUID,
    actor_user_id: str | uuid.UUID | None = None,
    actor_ip: str = "127.0.0.1",
    storage_root: Path | None = None,
) -> Task | None:
    """Transition a task to approved, set retention delete_at, wipe processing_wrapped_key, log audit."""
    tid = uuid.UUID(str(task_id))
    task = db.get(Task, tid)
    if task is None:
        return None

    now = int(time.time())
    task.status = TaskStatus.APPROVED
    task.progress_pct = 100
    task.finished_at = now
    task.processing_wrapped_key = None

    orig = db.get(EncryptedOriginal, tid)
    if orig is not None:
        orig.delete_at = now + task.retention_s

    uid = uuid.UUID(str(actor_user_id)) if actor_user_id else task.owner_id
    log_audit_event(
        db=db,
        action=AuditAction.TASK_APPROVED,
        ip=actor_ip,
        user_id=uid,
        task_id=tid,
        details={
            "retention_s": task.retention_s,
            "delete_at": orig.delete_at if orig is not None else None,
        },
    )
    db.commit()
    _cleanup_work_dir(str(tid), storage_root=storage_root)
    return task


def run_retention_sweep_once(db: Session, storage_root: Path | None = None) -> int:
    """
    Crypto-shred all expired encrypted originals (delete_at <= now),
    delete previews and intermediate tracks/speech segments, mark original_deleted=True,
    and record AuditEvent('retention_purged').
    """
    now = int(time.time())
    expired = list(
        db.scalars(
            select(EncryptedOriginal).where(
                EncryptedOriginal.delete_at.is_not(None),
                EncryptedOriginal.delete_at <= now,
            )
        )
    )
    if not expired:
        return 0

    purged = 0
    for orig in expired:
        tid = orig.task_id
        task = db.get(Task, tid)

        # 1. Crypto-shred encrypted original file on disk
        secure_delete_file(Path(orig.path))

        # 2. Overwrite key material in DB before deleting the row
        orig.wrapped_key = os.urandom(max(32, len(orig.wrapped_key)))
        orig.nonce = os.urandom(12)
        orig.kdf_salt = os.urandom(16)
        db.flush()
        db.delete(orig)

        # 3. Remove preview file (keep outputs/{task_id}.{ext} until editor deletes task)
        if task is not None and task.media_format:
            prev = preview_file_path(str(tid), task.media_format, root=storage_root)
            secure_delete_file(prev)
        _cleanup_work_dir(str(tid), storage_root=storage_root)

        # 4. Delete intermediate data (tracks, speech_segments)
        db.execute(delete(Track).where(Track.task_id == tid))
        db.execute(delete(SpeechSegment).where(SpeechSegment.task_id == tid))

        # 5. Update task flags and wipe any ephemeral key
        if task is not None:
            task.original_deleted = True
            task.processing_wrapped_key = None

        # 6. Immutable audit log entry
        log_audit_event(
            db=db,
            action=AuditAction.RETENTION_PURGED,
            ip="127.0.0.1",
            user_id=None,
            task_id=tid,
            details={"purged_at": now},
        )
        purged += 1

    db.commit()
    return purged


@celery_app.task(name="backend.finalize_preview", queue="backend")
def finalize_preview(results: Any, task_id: str) -> dict[str, Any]:
    """Chord/chain callback combining video_anon and audio_anon into previews/{task_id}.{ext}."""
    settings = get_settings()
    ensure_storage_dirs(settings.storage_root)

    items = results if isinstance(results, list) else [results]
    video_res: dict[str, Any] = {}
    audio_res: dict[str, Any] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        if "video_path" in item or "faces" in item or "frames" in item:
            video_res = item
        if "audio_path" in item or "words_removed" in item:
            audio_res = item

    tid = uuid.UUID(task_id)
    session_factory = get_session_factory()
    with session_factory() as db:
        task = db.get(Task, tid)
        if task is None:
            _cleanup_work_dir(task_id, settings.storage_root)
            return {"task_id": task_id, "status": "missing"}

        ext = task.media_format or "mp4"
        dest_preview = preview_file_path(task_id, ext, root=settings.storage_root)
        _mux_preview_files(
            video_path=video_res.get("video_path"),
            audio_path=audio_res.get("audio_path"),
            dest_path=dest_preview,
        )

        stats = db.get(TaskStats, tid)
        if stats is None:
            stats = TaskStats(task_id=tid)
            db.add(stats)

        stats.faces = int(video_res.get("faces", stats.faces or 0))
        stats.plates = int(video_res.get("plates", stats.plates or 0))
        stats.texts = int(video_res.get("texts", stats.texts or 0))
        stats.words_removed = int(audio_res.get("words_removed", stats.words_removed or 0))
        stats.frames = int(video_res.get("frames", stats.frames or 0))
        if video_res.get("fps"):
            stats.fps = float(video_res["fps"])

        processing_s = max(
            float(video_res.get("processing_s", 0.0)),
            float(audio_res.get("processing_s", 0.0)),
        )
        if stats.duration_s > 0 and processing_s > 0:
            stats.rtf = round(processing_s / float(stats.duration_s), 4)

        task.status = TaskStatus.REVIEW
        task.progress_pct = 100
        task.error_message = None
        db.commit()

    _cleanup_work_dir(task_id, settings.storage_root)
    return {"task_id": task_id, "status": TaskStatus.REVIEW.value}


@celery_app.task(name="backend.after_audio_render", queue="backend")
def after_audio_render(
    audio_result: dict[str, Any] | None,
    task_id: str,
    actor_user_id: str | None = None,
    actor_ip: str = "127.0.0.1",
) -> dict[str, Any]:
    """Continue approval pipeline after audio.render_audio finishes."""
    settings = get_settings()
    ensure_storage_dirs(settings.storage_root)
    tid = uuid.UUID(task_id)
    audio_path = (audio_result or {}).get("audio_path")

    session_factory = get_session_factory()
    with session_factory() as db:
        task = db.get(Task, tid)
        if task is None:
            return {"task_id": task_id, "status": "missing"}

        if task.media_format == "mp3":
            dest_out = output_file_path(task_id, "mp3", root=settings.storage_root)
            dest_out.parent.mkdir(parents=True, exist_ok=True)
            if audio_path and Path(audio_path).is_file():
                if Path(audio_path).resolve() != dest_out.resolve():
                    shutil.copy2(str(audio_path), str(dest_out))
            finalize_task_approval(
                db=db,
                task_id=tid,
                actor_user_id=actor_user_id,
                actor_ip=actor_ip,
                storage_root=settings.storage_root,
            )
            return {"task_id": task_id, "status": TaskStatus.APPROVED.value}

        if not task.processing_wrapped_key:
            task.status = TaskStatus.FAILED
            task.error_message = "Brak tymczasowego klucza szyfrowania do wyrenderowania pliku końcowego."
            db.commit()
            return {"task_id": task_id, "status": TaskStatus.FAILED.value}

        dek = unwrap_dek(task.processing_wrapped_key, settings.server_master_key)
        dek_b64 = base64.b64encode(dek).decode("ascii")

    render_sig = signature(
        "video.render_final",
        args=[task_id, dek_b64, audio_path],
        queue="video",
        immutable=True,
    )
    finish_sig = signature(
        "backend.finalize_approval",
        args=[task_id, actor_user_id, actor_ip],
        queue="backend",
    )
    err_sig = signature("backend.mark_failed", args=[task_id], queue="backend", immutable=True)
    chain(render_sig, finish_sig).apply_async(link_error=err_sig)
    return {"task_id": task_id, "status": TaskStatus.RENDERING.value}


@celery_app.task(name="backend.after_preview_audio", queue="backend")
def after_preview_audio(
    audio_result: dict[str, Any] | None,
    task_id: str,
    dek_b64: str,
) -> dict[str, Any]:
    """Update preview after audio.render_audio finishes during review corrections."""
    settings = get_settings()
    ensure_storage_dirs(settings.storage_root)
    audio_path = (audio_result or {}).get("audio_path")

    session_factory = get_session_factory()
    with session_factory() as db:
        task = db.get(Task, uuid.UUID(task_id))
        if task is None:
            return {"task_id": task_id, "status": "missing"}
        ext = task.media_format or "mp4"

    if ext == "mp3":
        dest_prev = preview_file_path(task_id, "mp3", root=settings.storage_root)
        dest_prev.parent.mkdir(parents=True, exist_ok=True)
        if audio_path and Path(audio_path).is_file():
            tmp_prev = dest_prev.with_suffix(".mp3.tmp")
            shutil.copy2(str(audio_path), str(tmp_prev))
            shutil.move(str(tmp_prev), str(dest_prev))
        return {"task_id": task_id, "preview_path": str(dest_prev)}

    celery_app.send_task(
        "video.render_preview",
        args=[task_id, dek_b64, audio_path],
        queue="video",
    )
    return {"task_id": task_id, "status": "rendering_preview"}


@celery_app.task(name="backend.finalize_approval", queue="backend")
def finalize_approval(
    render_result: dict[str, Any] | None,
    task_id: str,
    actor_user_id: str | None = None,
    actor_ip: str = "127.0.0.1",
) -> dict[str, Any]:
    """Final callback after video.render_final completes."""
    settings = get_settings()
    session_factory = get_session_factory()
    with session_factory() as db:
        finalize_task_approval(
            db=db,
            task_id=task_id,
            actor_user_id=actor_user_id,
            actor_ip=actor_ip,
            storage_root=settings.storage_root,
        )
    return {"task_id": task_id, "status": TaskStatus.APPROVED.value}


@celery_app.task(name="backend.mark_failed", queue="backend")
def mark_failed(task_id: str, error_message: str | None = None) -> dict[str, Any]:
    """Mark task as failed, wipe processing_wrapped_key, and remove temporary work directory."""
    settings = get_settings()
    tid = uuid.UUID(task_id)
    session_factory = get_session_factory()
    with session_factory() as db:
        task = db.get(Task, tid)
        if task is not None:
            task.status = TaskStatus.FAILED
            task.processing_wrapped_key = None
            if not task.error_message:
                task.error_message = (
                    error_message
                    or "Przetwarzanie materiału zakończyło się błędem. Sprawdź poprawność pliku."
                )
            db.commit()
    _cleanup_work_dir(task_id, settings.storage_root)
    return {"task_id": task_id, "status": TaskStatus.FAILED.value}


@celery_app.task(name="backend.run_retention_sweep", queue="backend")
def run_retention_sweep() -> dict[str, int]:
    """Periodic Celery Beat task (every 5 s) executing retention crypto-shredding."""
    settings = get_settings()
    session_factory = get_session_factory()
    with session_factory() as db:
        count = run_retention_sweep_once(db, storage_root=settings.storage_root)
    return {"purged": count}
