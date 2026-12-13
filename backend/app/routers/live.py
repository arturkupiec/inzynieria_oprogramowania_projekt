"""Live RTSP stream proxy endpoints (WF-24, WF-25)."""

from __future__ import annotations

import time
import uuid

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.config import get_backend_config
from app.db import get_db
from app.deps import get_client_ip, require_roles
from app.models import ReporterProfile, Task, TaskStats, User
from app.routers.settings import get_default_retention_s
from app.routers.tasks import task_to_response
from app.schemas import LiveStartRequest, LiveStartResponse, LiveStatusResponse, TaskResponse
from app.security import decrypt_json_field
from shared.enums import AuditAction, TaskStatus, TaskType, UserRole

router = APIRouter(prefix="/live", tags=["live"])


def _get_owned_live_task(db: Session, task_id: uuid.UUID, editor: User) -> Task:
    task = db.get(Task, task_id)
    if task is None or task.type != TaskType.LIVE:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono sesji transmisji na żywo.",
        )
    if task.owner_id != editor.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Brak dostępu do transmisji innego użytkownika.",
        )
    return task


@router.get("", response_model=list[TaskResponse])
def list_live_streams(
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> list[TaskResponse]:
    cfg = get_backend_config()
    tasks = db.scalars(
        select(Task)
        .where(Task.owner_id == editor.id, Task.type == TaskType.LIVE)
        .order_by(Task.created_at.desc())
    ).all()
    return [task_to_response(t, db, cfg.shared.storage_root) for t in tasks]


@router.post("/start", response_model=LiveStartResponse, status_code=status.HTTP_201_CREATED)
async def start_live_stream(
    payload: LiveStartRequest,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> LiveStartResponse:
    cfg = get_backend_config()
    src = payload.source_url.strip()
    if not (src.startswith("rtsp://") or src.startswith("rtsps://")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Adres źródła transmisji musi zaczynać się od rtsp:// lub rtsps://.",
        )

    if not (payload.scope_face or payload.scope_txt or payload.scope_voice):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Należy wybrać co najmniej jedną opcję zakresu anonimizacji (FACE, TXT lub VOICE).",
        )

    default_ret = get_default_retention_s(db)
    effective_ret = default_ret
    if payload.retention_s is not None:
        if payload.retention_s > default_ret:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Redaktor może wyłącznie skrócić okres retencji względem domyślnego "
                    f"ustawienia administratora ({default_ret} s)."
                ),
            )
        effective_ret = payload.retention_s

    reporter_face_embeddings = None
    reporter_voice_embedding = None
    if payload.reporter_id is not None:
        reporter = db.get(ReporterProfile, payload.reporter_id)
        if reporter is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Wybrany profil reportera nie istnieje.",
            )
        reporter_face_embeddings = decrypt_json_field(
            reporter.face_embeddings_encrypted, cfg.shared.server_master_key
        )
        reporter_voice_embedding = decrypt_json_field(
            reporter.voice_embedding_encrypted, cfg.shared.server_master_key
        )

    task_id = uuid.uuid4()
    public_rtsp = f"{cfg.shared.rtsp_public_base.rstrip('/')}/live/{task_id}"
    internal_rtsp = f"{cfg.shared.mediamtx_rtsp_url.rstrip('/')}/live/{task_id}"

    task = Task(
        id=task_id,
        owner_id=editor.id,
        type=TaskType.LIVE,
        original_filename=f"Transmisja RTSP {str(task_id)[:8]}",
        media_format="rtsp",
        video_codec="h264",
        scope_face=payload.scope_face,
        scope_txt=payload.scope_txt,
        scope_voice=payload.scope_voice,
        reporter_id=payload.reporter_id,
        status=TaskStatus.PROCESSING,
        progress_pct=0,
        rtsp_source_url=src,
        rtsp_output_url=public_rtsp,
        retention_s=effective_ret,
        original_deleted=True,
        created_at=int(time.time()),
    )
    stats = TaskStats(task_id=task_id)
    db.add(task)
    db.add(stats)
    db.commit()

    live_body = {
        "task_id": str(task_id),
        "source_url": src,
        "output_rtsp_url": internal_rtsp,
        "scope_face": payload.scope_face,
        "scope_txt": payload.scope_txt,
        "scope_voice": payload.scope_voice,
        "reporter_face_embeddings": reporter_face_embeddings,
        "reporter_voice_embedding": reporter_voice_embedding,
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{cfg.shared.live_service_url.rstrip('/')}/streams/start",
                json=live_body,
            )
            resp.raise_for_status()
    except Exception as exc:
        task.status = TaskStatus.FAILED
        task.error_message = f"Nie udało się uruchomić transmisji w usłudze RTSP: {exc}"
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Nie udało się uruchomić transmisji na żywo w usłudze przetwarzania RTSP.",
        ) from exc

    log_audit_event(
        db=db,
        action=AuditAction.LIVE_STARTED,
        ip=get_client_ip(request),
        user_id=editor.id,
        task_id=task_id,
        details={"source_url": src, "output_rtsp_url": public_rtsp},
    )
    db.commit()

    return LiveStartResponse(
        task_id=str(task_id),
        output_rtsp_url=public_rtsp,
        status=task.status,
    )


@router.post("/{task_id}/stop", response_model=TaskResponse)
async def stop_live_stream(
    task_id: uuid.UUID,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> TaskResponse:
    cfg = get_backend_config()
    task = _get_owned_live_task(db, task_id, editor)

    live_stats: dict = {}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{cfg.shared.live_service_url.rstrip('/')}/streams/{task_id}/stop"
            )
            if resp.status_code < 400:
                live_stats = resp.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Nie udało się zatrzymać transmisji w usłudze RTSP: {exc}",
        ) from exc

    now = int(time.time())
    task.status = TaskStatus.APPROVED
    task.progress_pct = 100
    task.finished_at = now

    stats = db.get(TaskStats, task.id)
    if stats is None:
        stats = TaskStats(task_id=task.id)
        db.add(stats)

    stats.faces = int(live_stats.get("faces", stats.faces))
    stats.plates = int(live_stats.get("plates", stats.plates))
    stats.texts = int(live_stats.get("texts", stats.texts))
    stats.words_removed = int(live_stats.get("words_removed", stats.words_removed))
    stats.frames = int(live_stats.get("frames", stats.frames))
    stats.fps = float(live_stats.get("fps", stats.fps))
    stats.rtf = float(live_stats.get("rtf", stats.rtf))
    stats.bytes_in = int(live_stats.get("bytes_in", stats.bytes_in))
    stats.duration_s = int(
        live_stats.get("duration_s", max(0, now - task.created_at))
    )

    log_audit_event(
        db=db,
        action=AuditAction.LIVE_STOPPED,
        ip=get_client_ip(request),
        user_id=editor.id,
        task_id=task.id,
        details={"duration_s": stats.duration_s, "frames": stats.frames},
    )
    db.commit()
    return task_to_response(task, db, cfg.shared.storage_root)


@router.get("/{task_id}/status", response_model=LiveStatusResponse)
async def get_live_stream_status(
    task_id: uuid.UUID,
    request: Request,
    editor: User = Depends(require_roles(UserRole.EDITOR)),
    db: Session = Depends(get_db),
) -> LiveStatusResponse:
    cfg = get_backend_config()
    task = _get_owned_live_task(db, task_id, editor)

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                f"{cfg.shared.live_service_url.rstrip('/')}/streams/{task_id}/status"
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Nie udało się pobrać statusu transmisji z usługi RTSP: {exc}",
        ) from exc

    if data.get("failsafe_active"):
        log_audit_event(
            db=db,
            action=AuditAction.LIVE_FAILSAFE_TRIGGERED,
            ip=get_client_ip(request),
            user_id=editor.id,
            task_id=task.id,
            details={
                "reason": data.get("failsafe_reason"),
                "latency_ms": data.get("latency_ms"),
            },
        )
        db.commit()

    return LiveStatusResponse(
        task_id=str(task.id),
        running=bool(data.get("running", False)),
        failsafe_active=bool(data.get("failsafe_active", False)),
        failsafe_reason=data.get("failsafe_reason"),
        latency_ms=float(data.get("latency_ms", 0.0)),
        fps=float(data.get("fps", 0.0)),
        buffer_fill_s=float(data.get("buffer_fill_s", 0.0)),
    )
