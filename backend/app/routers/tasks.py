"""File anonymization task lifecycle: upload, review, preview (Range), corrections, approve, result."""

from __future__ import annotations

import base64
import shutil
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from celery import chain, chord, signature
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.celery_app import celery_app
from app.config import get_backend_config
from app.db import get_db
from app.deps import get_client_ip, require_roles
from app.media import MediaValidationError, media_content_type, validate_and_encrypt_upload
from app.models import (
    EncryptedOriginal,
    ReporterProfile,
    SpeechSegment,
    Task,
    TaskStats,
    Track,
    User,
)
from app.routers.settings import get_default_retention_s
from app.schemas import (
    CorrectionsRequest,
    ReviewResponse,
    SpeechSegmentResponse,
    TaskResponse,
    TrackResponse,
)
from app.security import decrypt_text_field, encrypt_text_field
from app.tasks import finalize_task_approval
from shared.crypto import (
    derive_kek_argon2id,
    encrypt_stream_to_file,
    generate_dek,
    generate_nonce,
    generate_salt,
    iter_decrypted_chunks,
    secure_delete_file,
    unwrap_dek,
    wrap_dek,
)
from shared.enums import (
    AuditAction,
    SpeechAction,
    TaskStatus,
    TaskType,
    TrackCategory,
    TrackSource,
    UserRole,
)
from shared.storage import (
    ensure_storage_dirs,
    original_file_path,
    output_file_path,
    preview_file_path,
    work_dir_path,
)

router = APIRouter(prefix="/tasks", tags=["tasks"])

_RANGE_CHUNK_SIZE = 64 * 1024


def _task_has_result(task: Task, storage_root: Path) -> bool:
    if task.status != TaskStatus.APPROVED or not task.media_format or task.type != TaskType.FILE:
        return False
    return output_file_path(str(task.id), task.media_format, root=storage_root).is_file()


def task_to_response(task: Task, db: Session, storage_root: Path) -> TaskResponse:
    orig = db.get(EncryptedOriginal, task.id)
    return TaskResponse(
        id=str(task.id),
        type=task.type,
        original_filename=task.original_filename,
        media_format=task.media_format,
        video_codec=task.video_codec,
        width=task.width,
        height=task.height,
        fps=task.fps,
        scope_face=task.scope_face,
        scope_txt=task.scope_txt,
        scope_voice=task.scope_voice,
        reporter_id=str(task.reporter_id) if task.reporter_id else None,
        status=task.status,
        progress_pct=task.progress_pct,
        error_message=task.error_message,
        retention_s=task.retention_s,
        original_deleted=task.original_deleted,
        created_at=task.created_at,
        finished_at=task.finished_at,
        delete_at=orig.delete_at if orig is not None else None,
        rtsp_source_url=task.rtsp_source_url,
        rtsp_output_url=task.rtsp_output_url,
        has_result=_task_has_result(task, storage_root),
    )


def _get_owned_file_task(db: Session, task_id: uuid.UUID, editor: User) -> Task:
    task = db.get(Task, task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono zadania.",
        )
    if task.owner_id != editor.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Brak dostępu do zadania należącego do innego użytkownika.",
        )
    return task


def _build_review_response(task: Task, db: Session) -> ReviewResponse:
    cfg = get_backend_config()
    tracks = db.scalars(
        select(Track)
        .where(Track.task_id == task.id)
        .order_by(Track.pseudonym.asc(), Track.id.asc())
    ).all()
    segments = db.scalars(
        select(SpeechSegment)
        .where(SpeechSegment.task_id == task.id)
        .order_by(SpeechSegment.start_ms.asc(), SpeechSegment.end_ms.asc())
    ).all()

    track_items = [
        TrackResponse(
            id=str(t.id),
            category=t.category,
            pseudonym=t.pseudonym,
            is_reporter=t.is_reporter,
            boxes=list(t.boxes or []),
            source=t.source,
            enabled=t.enabled,
        )
        for t in tracks
    ]

    segment_items = [
        SpeechSegmentResponse(
            id=str(s.id),
            speaker=s.speaker,
            start_ms=s.start_ms,
            end_ms=s.end_ms,
            text=decrypt_text_field(s.text_encrypted, cfg.shared.server_master_key),
            pii_type=s.pii_type,
            action=s.action,
            source=s.source,
            is_reporter=s.is_reporter,
        )
        for s in segments
    ]

    prev_path = preview_file_path(str(task.id), task.media_format or "mp4", root=cfg.shared.storage_root)
    preview_version = int(prev_path.stat().st_mtime_ns) if prev_path.is_file() else 0

    return ReviewResponse(
        task=task_to_response(task, db, cfg.shared.storage_root),
        tracks=track_items,
        speech_segments=segment_items,
        preview_url=f"/api/tasks/{task.id}/preview",
        preview_version=preview_version,
    )


def _dispatch_processing_pipeline(task: Task, dek: bytes) -> None:
    cfg = get_backend_config()
    if not cfg.celery_dispatch_enabled:
        return
    tid = str(task.id)
    dek_b64 = base64.b64encode(dek).decode("ascii")
    err_sig = signature("backend.mark_failed", args=[tid], queue="backend", immutable=True)
    fin_sig = signature("backend.finalize_preview", args=[tid], queue="backend")

    if task.media_format == "mp3":
        audio_sig = signature(
            "audio.process_file", args=[tid, dek_b64], queue="audio", immutable=True
        )
        chain(audio_sig, fin_sig).apply_async(link_error=err_sig)
    else:
        video_sig = signature(
            "video.process_file", args=[tid, dek_b64], queue="video", immutable=True
        )
        audio_sig = signature(
            "audio.process_file", args=[tid, dek_b64], queue="audio", immutable=True
        )
        chord([video_sig, audio_sig], fin_sig).apply_async(link_error=err_sig)


@router.get("", response_model=list[TaskResponse])
def list_tasks(
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> list[TaskResponse]:
    cfg = get_backend_config()
    tasks = db.scalars(
        select(Task)
        .where(Task.owner_id == editor.id, Task.type == TaskType.FILE)
        .order_by(Task.created_at.desc())
    ).all()
    return [task_to_response(t, db, cfg.shared.storage_root) for t in tasks]


@router.post("", response_model=TaskResponse, status_code=status.HTTP_201_CREATED)
def create_task(
    request: Request,
    file: UploadFile = File(...),
    scope_face: bool = Form(True),
    scope_txt: bool = Form(True),
    scope_voice: bool = Form(True),
    reporter_id: str | None = Form(default=None),
    retention_s: str | None = Form(default=None),
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> TaskResponse:
    cfg = get_backend_config()
    ensure_storage_dirs(cfg.shared.storage_root)

    # Validate optional reporter_id
    parsed_reporter_id: uuid.UUID | None = None
    if reporter_id and reporter_id.strip():
        try:
            parsed_reporter_id = uuid.UUID(reporter_id.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Nieprawidłowy identyfikator profilu reportera.",
            ) from exc
        if db.get(ReporterProfile, parsed_reporter_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Wybrany profil reportera nie istnieje.",
            )

    # Validate retention (WF-28: editor may only shorten relative to admin default)
    default_ret = get_default_retention_s(db)
    effective_retention = default_ret
    if retention_s is not None and str(retention_s).strip() != "":
        try:
            req_ret = int(str(retention_s).strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Nieprawidłowa wartość okresu retencji.",
            ) from exc
        if req_ret < 5 or req_ret > 604800:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Okres retencji musi mieścić się w przedziale od 5 sekund do 7 dni (604800 s).",
            )
        if req_ret > default_ret:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Redaktor może wyłącznie skrócić okres retencji względem domyślnego "
                    f"ustawienia administratora ({default_ret} s)."
                ),
            )
        effective_retention = req_ret

    if not (scope_face or scope_txt or scope_voice):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Należy wybrać co najmniej jedną opcję zakresu anonimizacji (FACE, TXT lub VOICE).",
        )

    task_id = uuid.uuid4()
    dek = generate_dek()
    nonce = generate_nonce()
    kdf_salt = generate_salt()
    enc_path = original_file_path(str(task_id), root=cfg.shared.storage_root)

    try:
        media_info = validate_and_encrypt_upload(
            file_obj=file.file,
            dest_path=enc_path,
            dek=dek,
            base_nonce=nonce,
            task_id=str(task_id),
        )
    except MediaValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # WF-08 / T-04: for MP3 files, FACE and TXT are inactive; VOICE must be enabled
    eff_face = scope_face
    eff_txt = scope_txt
    eff_voice = scope_voice
    if media_info.media_format == "mp3":
        eff_face = False
        eff_txt = False
        if not eff_voice:
            secure_delete_file(enc_path)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Dla pliku MP3 opcje FACE i TXT są nieaktywne — należy włączyć opcję VOICE.",
            )

    # Double-wrap DEK:
    # 1. Argon2id(RESTORER_KEY_PASSWORD, kdf_salt) -> encrypted_originals.wrapped_key
    # 2. SERVER_MASTER_KEY -> tasks.processing_wrapped_key (wiped to NULL on approved/failed)
    restorer_kek = derive_kek_argon2id(cfg.shared.restorer_key_password, kdf_salt)
    restorer_wrapped_dek = wrap_dek(dek, restorer_kek)
    processing_wrapped_dek = wrap_dek(dek, cfg.shared.server_master_key)

    now = int(time.time())
    task = Task(
        id=task_id,
        owner_id=editor.id,
        type=TaskType.FILE,
        original_filename=(file.filename or f"material.{media_info.media_format}")[:512],
        media_format=media_info.media_format,
        video_codec=media_info.video_codec,
        width=media_info.width,
        height=media_info.height,
        fps=media_info.fps,
        scope_face=eff_face,
        scope_txt=eff_txt,
        scope_voice=eff_voice,
        reporter_id=parsed_reporter_id,
        status=TaskStatus.QUEUED,
        progress_pct=0,
        retention_s=effective_retention,
        processing_wrapped_key=processing_wrapped_dek,
        original_deleted=False,
        created_at=now,
    )
    orig = EncryptedOriginal(
        task_id=task_id,
        path=str(enc_path),
        nonce=nonce,
        wrapped_key=restorer_wrapped_dek,
        kdf_salt=kdf_salt,
        sha256=media_info.sha256,
        delete_at=None,
    )
    stats = TaskStats(
        task_id=task_id,
        faces=0,
        plates=0,
        texts=0,
        words_removed=0,
        frames=0,
        fps=float(media_info.fps or 0.0),
        rtf=0.0,
        bytes_in=media_info.bytes_in,
        duration_s=max(1, int(round(media_info.duration_s))),
    )

    db.add(task)
    db.add(orig)
    db.add(stats)
    log_audit_event(
        db=db,
        action=AuditAction.TASK_CREATED,
        ip=get_client_ip(request),
        user_id=editor.id,
        task_id=task_id,
        details={
            "filename": task.original_filename,
            "media_format": task.media_format,
            "scope_face": eff_face,
            "scope_txt": eff_txt,
            "scope_voice": eff_voice,
            "retention_s": effective_retention,
            "bytes_in": media_info.bytes_in,
        },
    )
    db.commit()

    try:
        _dispatch_processing_pipeline(task, dek)
    except Exception:
        task.status = TaskStatus.FAILED
        task.processing_wrapped_key = None
        task.error_message = "Nie udało się zlecić zadania do kolejki przetwarzania."
        db.commit()

    return task_to_response(task, db, cfg.shared.storage_root)


@router.get("/{task_id}", response_model=TaskResponse)
def get_task(
    task_id: uuid.UUID,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> TaskResponse:
    cfg = get_backend_config()
    task = _get_owned_file_task(db, task_id, editor)
    return task_to_response(task, db, cfg.shared.storage_root)


@router.delete("/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_task(
    task_id: uuid.UUID,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> Response:
    cfg = get_backend_config()
    task = _get_owned_file_task(db, task_id, editor)

    # Remove output, preview, encrypted original (crypto-shred), and work dir
    if task.media_format:
        output_file_path(str(task.id), task.media_format, root=cfg.shared.storage_root).unlink(
            missing_ok=True
        )
        secure_delete_file(
            preview_file_path(str(task.id), task.media_format, root=cfg.shared.storage_root)
        )
    orig = db.get(EncryptedOriginal, task.id)
    if orig is not None:
        secure_delete_file(Path(orig.path))
    wdir = work_dir_path(str(task.id), root=cfg.shared.storage_root)
    if wdir.exists():
        shutil.rmtree(wdir, ignore_errors=True)

    filename = task.original_filename
    db.delete(task)
    log_audit_event(
        db=db,
        action=AuditAction.TASK_DELETED,
        ip=get_client_ip(request),
        user_id=editor.id,
        task_id=task_id,
        details={"filename": filename},
    )
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{task_id}/review", response_model=ReviewResponse)
def get_task_review(
    task_id: uuid.UUID,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> ReviewResponse:
    task = _get_owned_file_task(db, task_id, editor)
    return _build_review_response(task, db)


def _iter_file_range(path: Path, start: int, length: int) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        remaining = length
        while remaining > 0:
            chunk = f.read(min(_RANGE_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get("/{task_id}/preview")
def stream_task_preview(
    task_id: uuid.UUID,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> Response:
    cfg = get_backend_config()
    task = _get_owned_file_task(db, task_id, editor)
    ext = task.media_format or "mp4"
    preview_path = preview_file_path(str(task.id), ext, root=cfg.shared.storage_root)
    if not preview_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Plik podglądu nie jest dostępny dla tego zadania.",
        )

    file_size = preview_path.stat().st_size
    content_type = media_content_type(task.media_format)
    range_header = request.headers.get("range")

    if not range_header:
        return StreamingResponse(
            _iter_file_range(preview_path, 0, file_size),
            status_code=status.HTTP_200_OK,
            media_type=content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )

    if not range_header.startswith("bytes="):
        raise HTTPException(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            detail="Nieobsługiwany format nagłówka Range.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    range_spec = range_header[len("bytes=") :].split(",")[0].strip()
    if "-" not in range_spec:
        raise HTTPException(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            detail="Nieprawidłowy zakres bajtów w nagłówku Range.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    start_s, end_s = range_spec.split("-", 1)
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                raise ValueError("empty suffix")
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            detail="Nieprawidłowy zakres bajtów w nagłówku Range.",
            headers={"Content-Range": f"bytes */{file_size}"},
        ) from exc

    if start < 0 or start >= file_size or end < start:
        raise HTTPException(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            detail="Żądany zakres bajtów wykracza poza rozmiar pliku.",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    end = min(end, file_size - 1)
    chunk_len = end - start + 1

    return StreamingResponse(
        _iter_file_range(preview_path, start, chunk_len),
        status_code=status.HTTP_206_PARTIAL_CONTENT,
        media_type=content_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_len),
        },
    )


@router.post("/{task_id}/corrections", response_model=ReviewResponse)
def save_task_corrections(
    task_id: uuid.UUID,
    payload: CorrectionsRequest,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> ReviewResponse:
    cfg = get_backend_config()
    task = _get_owned_file_task(db, task_id, editor)

    if task.status != TaskStatus.REVIEW:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Korekty można zapisywać wyłącznie dla zadań o statusie 'Do przeglądu'.",
        )

    if payload.disabled_track_ids:
        for tid in payload.disabled_track_ids:
            tr = db.get(Track, tid)
            if tr is not None and tr.task_id == task.id:
                tr.enabled = False

    if payload.enabled_track_ids:
        for tid in payload.enabled_track_ids:
            tr = db.get(Track, tid)
            if tr is not None and tr.task_id == task.id:
                tr.enabled = True

    created_manual_track_ids: list[str] = []
    if payload.manual_tracks:
        existing_manual_count = (
            db.scalar(
                select(func.count())
                .select_from(Track)
                .where(Track.task_id == task.id, Track.source == TrackSource.MANUAL)
            )
            or 0
        )
        cat_label = {
            TrackCategory.FACE: "Osoba (ręczna)",
            TrackCategory.PLATE: "Tablica (ręczna)",
            TrackCategory.TEXT: "Tekst (ręczny)",
        }
        for offset, m in enumerate(payload.manual_tracks, start=1):
            tr = Track(
                task_id=task.id,
                category=m.category,
                pseudonym=f"{cat_label[m.category]} {existing_manual_count + offset}",
                is_reporter=False,
                boxes=[[m.frame, m.x, m.y, m.w, m.h]],
                source=TrackSource.MANUAL,
                enabled=True,
            )
            db.add(tr)
            db.flush()
            created_manual_track_ids.append(str(tr.id))

    if payload.speech_updates:
        for upd in payload.speech_updates:
            seg = db.get(SpeechSegment, upd.segment_id)
            if seg is not None and seg.task_id == task.id:
                seg.action = upd.action

    if payload.manual_speech_beeps:
        for mb in payload.manual_speech_beeps:
            if mb.end_ms <= mb.start_ms:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Czas zakończenia ręcznego wyciszenia musi być większy niż czas rozpoczęcia.",
                )
            seg = SpeechSegment(
                task_id=task.id,
                speaker="Ręczne wyciszenie",
                start_ms=mb.start_ms,
                end_ms=mb.end_ms,
                text_encrypted=encrypt_text_field(
                    "[Ręczne wyciszenie]", cfg.shared.server_master_key
                ),
                pii_type=None,
                action=SpeechAction.BEEP,
                source=TrackSource.MANUAL,
                is_reporter=False,
            )
            db.add(seg)

    log_audit_event(
        db=db,
        action=AuditAction.TASK_CORRECTIONS_SAVED,
        ip=get_client_ip(request),
        user_id=editor.id,
        task_id=task.id,
        details={
            "disabled_tracks": len(payload.disabled_track_ids),
            "enabled_tracks": len(payload.enabled_track_ids),
            "manual_tracks": len(created_manual_track_ids),
            "speech_updates": len(payload.speech_updates),
            "manual_speech_beeps": len(payload.manual_speech_beeps),
        },
    )
    db.commit()

    # Dispatch forward tracking for newly created manual video masks and refresh preview
    has_video_changes = bool(
        payload.disabled_track_ids or payload.enabled_track_ids or created_manual_track_ids
    )
    has_speech_changes = bool(payload.speech_updates or payload.manual_speech_beeps)
    if (
        (has_video_changes or has_speech_changes)
        and task.processing_wrapped_key
        and cfg.celery_dispatch_enabled
    ):
        dek = unwrap_dek(task.processing_wrapped_key, cfg.shared.server_master_key)
        dek_b64 = base64.b64encode(dek).decode("ascii")
        tid = str(task.id)

        if task.media_format == "mp3":
            if has_speech_changes:
                audio_sig = signature("audio.render_audio", args=[tid, dek_b64], queue="audio", immutable=True)
                prev_sig = signature("backend.after_preview_audio", args=[tid, dek_b64], queue="backend")
                chain(audio_sig, prev_sig).apply_async()
        elif task.media_format in ("mp4", "mov"):
            if has_speech_changes:
                audio_sig = signature("audio.render_audio", args=[tid, dek_b64], queue="audio", immutable=True)
                after_audio_sig = signature("backend.after_preview_audio", args=[tid, dek_b64], queue="backend")
                preview_sig = chain(audio_sig, after_audio_sig)
            else:
                preview_sig = signature(
                    "video.render_preview", args=[tid, dek_b64], queue="video", immutable=True
                )

            if created_manual_track_ids:
                track_sigs = [
                    signature(
                        "video.track_manual_mask",
                        args=[tid, track_id_str, dek_b64],
                        queue="video",
                        immutable=True,
                    )
                    for track_id_str in created_manual_track_ids
                ]
                if len(track_sigs) == 1:
                    chain(track_sigs[0], preview_sig).apply_async()
                else:
                    chord(track_sigs, preview_sig).apply_async()
            else:
                preview_sig.apply_async()

    return _build_review_response(task, db)


class _ChunkStreamReader:
    """Minimal readable binary stream adapter over decrypted AES-GCM chunks (no disk plaintext)."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._buf = bytearray()

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            for chunk in self._chunks:
                self._buf.extend(chunk)
            out = bytes(self._buf)
            self._buf.clear()
            return out
        while len(self._buf) < size:
            try:
                self._buf.extend(next(self._chunks))
            except StopIteration:
                break
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out


@router.post("/{task_id}/new-version", response_model=TaskResponse, status_code=status.HTTP_201_CREATED)
def create_task_new_version(
    task_id: uuid.UUID,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> TaskResponse:
    """Create a fresh editable REVIEW version from a non-expired encrypted original."""
    cfg = get_backend_config()
    ensure_storage_dirs(cfg.shared.storage_root)
    task = _get_owned_file_task(db, task_id, editor)

    if task.type != TaskType.FILE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nową wersję można utworzyć wyłącznie dla zadań plikowych.",
        )

    now = int(time.time())
    orig = db.get(EncryptedOriginal, task.id)
    if (
        orig is None
        or task.original_deleted
        or (orig.delete_at is not None and orig.delete_at <= now)
        or not Path(orig.path).is_file()
    ):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Okres retencji upłynął — oryginał został trwale usunięty i nie można utworzyć nowej wersji.",
        )

    old_kek = derive_kek_argon2id(cfg.shared.restorer_key_password, orig.kdf_salt)
    old_dek = unwrap_dek(orig.wrapped_key, old_kek)

    new_task_id = uuid.uuid4()
    new_dek = generate_dek()
    new_nonce = generate_nonce()
    new_salt = generate_salt()
    new_enc_path = original_file_path(str(new_task_id), root=cfg.shared.storage_root)

    stream = _ChunkStreamReader(iter_decrypted_chunks(Path(orig.path), old_dek, orig.nonce, str(task.id)))
    sha256_hex, bytes_in = encrypt_stream_to_file(
        source=stream,
        dest_path=new_enc_path,
        dek=new_dek,
        base_nonce=new_nonce,
        task_id=str(new_task_id),
    )

    new_restorer_kek = derive_kek_argon2id(cfg.shared.restorer_key_password, new_salt)
    new_restorer_wrapped = wrap_dek(new_dek, new_restorer_kek)
    new_processing_wrapped = wrap_dek(new_dek, cfg.shared.server_master_key)

    new_task = Task(
        id=new_task_id,
        owner_id=editor.id,
        type=TaskType.FILE,
        original_filename=task.original_filename,
        media_format=task.media_format,
        video_codec=task.video_codec,
        width=task.width,
        height=task.height,
        fps=task.fps,
        scope_face=task.scope_face,
        scope_txt=task.scope_txt,
        scope_voice=task.scope_voice,
        reporter_id=task.reporter_id,
        status=TaskStatus.REVIEW,
        progress_pct=100,
        retention_s=task.retention_s,
        processing_wrapped_key=new_processing_wrapped,
        original_deleted=False,
        created_at=now,
    )
    new_orig = EncryptedOriginal(
        task_id=new_task_id,
        path=str(new_enc_path),
        nonce=new_nonce,
        wrapped_key=new_restorer_wrapped,
        kdf_salt=new_salt,
        sha256=sha256_hex,
        delete_at=None,
    )
    old_stats = db.get(TaskStats, task.id)
    new_stats = TaskStats(
        task_id=new_task_id,
        faces=old_stats.faces if old_stats else 0,
        plates=old_stats.plates if old_stats else 0,
        texts=old_stats.texts if old_stats else 0,
        words_removed=old_stats.words_removed if old_stats else 0,
        frames=old_stats.frames if old_stats else 0,
        fps=old_stats.fps if old_stats else float(task.fps or 0.0),
        rtf=old_stats.rtf if old_stats else 0.0,
        bytes_in=old_stats.bytes_in if old_stats else bytes_in,
        duration_s=old_stats.duration_s if old_stats else 0,
    )
    db.add(new_task)
    db.add(new_orig)
    db.add(new_stats)

    old_tracks = db.scalars(select(Track).where(Track.task_id == task.id)).all()
    for tr in old_tracks:
        db.add(
            Track(
                task_id=new_task_id,
                category=tr.category,
                pseudonym=tr.pseudonym,
                is_reporter=tr.is_reporter,
                boxes=list(tr.boxes or []),
                source=tr.source,
                enabled=tr.enabled,
            )
        )

    old_segs = db.scalars(select(SpeechSegment).where(SpeechSegment.task_id == task.id)).all()
    for seg in old_segs:
        db.add(
            SpeechSegment(
                task_id=new_task_id,
                speaker=seg.speaker,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                text_encrypted=seg.text_encrypted,
                pii_type=seg.pii_type,
                action=seg.action,
                source=seg.source,
                is_reporter=seg.is_reporter,
            )
        )

    ext = task.media_format or "mp4"
    old_preview = preview_file_path(str(task.id), ext, root=cfg.shared.storage_root)
    new_preview = preview_file_path(str(new_task_id), ext, root=cfg.shared.storage_root)
    new_preview.parent.mkdir(parents=True, exist_ok=True)
    if old_preview.is_file():
        shutil.copy2(str(old_preview), str(new_preview))
    else:
        old_output = output_file_path(str(task.id), ext, root=cfg.shared.storage_root)
        if old_output.is_file():
            shutil.copy2(str(old_output), str(new_preview))

    log_audit_event(
        db=db,
        action=AuditAction.TASK_CREATED,
        ip=get_client_ip(request),
        user_id=editor.id,
        task_id=new_task_id,
        details={
            "filename": new_task.original_filename,
            "cloned_from_task_id": str(task.id),
            "media_format": new_task.media_format,
            "retention_s": new_task.retention_s,
        },
    )
    db.commit()
    return task_to_response(new_task, db, cfg.shared.storage_root)


@router.post("/{task_id}/approve", response_model=TaskResponse, status_code=status.HTTP_202_ACCEPTED)
def approve_task(
    task_id: uuid.UUID,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> TaskResponse:
    cfg = get_backend_config()
    task = _get_owned_file_task(db, task_id, editor)

    if task.status == TaskStatus.APPROVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Zadanie zostało już zatwierdzone.",
        )
    if task.status != TaskStatus.REVIEW:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Zadanie można zatwierdzić dopiero po zakończeniu przetwarzania (status 'Do przeglądu').",
        )

    ip = get_client_ip(request)
    task.status = TaskStatus.RENDERING
    task.progress_pct = 0
    db.commit()

    if cfg.celery_dispatch_enabled and task.processing_wrapped_key:
        dek = unwrap_dek(task.processing_wrapped_key, cfg.shared.server_master_key)
        dek_b64 = base64.b64encode(dek).decode("ascii")
        tid = str(task.id)
        err_sig = signature("backend.mark_failed", args=[tid], queue="backend", immutable=True)
        audio_sig = signature(
            "audio.render_audio", args=[tid, dek_b64], queue="audio", immutable=True
        )
        next_sig = signature(
            "backend.after_audio_render",
            args=[tid, str(editor.id), ip],
            queue="backend",
        )
        chain(audio_sig, next_sig).apply_async(link_error=err_sig)
        return task_to_response(task, db, cfg.shared.storage_root)

    # Local/test fallback when Celery dispatch is disabled: promote preview -> output and finalize
    ext = task.media_format or "mp4"
    prev_path = preview_file_path(str(task.id), ext, root=cfg.shared.storage_root)
    out_path = output_file_path(str(task.id), ext, root=cfg.shared.storage_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if prev_path.is_file() and not out_path.is_file():
        shutil.copy2(str(prev_path), str(out_path))

    finalize_task_approval(
        db=db,
        task_id=task.id,
        actor_user_id=editor.id,
        actor_ip=ip,
        storage_root=cfg.shared.storage_root,
    )
    db.refresh(task)
    return task_to_response(task, db, cfg.shared.storage_root)


@router.get("/{task_id}/result")
def download_task_result(
    task_id: uuid.UUID,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> FileResponse:
    cfg = get_backend_config()
    task = _get_owned_file_task(db, task_id, editor)

    # WF-23 / T-12: Download strictly forbidden until status == approved
    if task.status != TaskStatus.APPROVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Plik wynikowy można pobrać dopiero po zatwierdzeniu zadania przez redaktora.",
        )

    ext = task.media_format or "mp4"
    out_path = output_file_path(str(task.id), ext, root=cfg.shared.storage_root)
    if not out_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Plik wynikowy nie istnieje lub został usunięty.",
        )

    base_name = Path(task.original_filename or f"wynik.{ext}").stem
    download_name = f"{base_name}_zanonimizowany.{ext}"
    return FileResponse(
        path=str(out_path),
        media_type=media_content_type(task.media_format),
        filename=download_name,
    )
