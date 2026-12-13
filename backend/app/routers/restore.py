"""Controlled original restoration endpoints (Restorer role ONLY, WF-26, WF-27, T-15, T-16)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from cryptography.exceptions import InvalidTag
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.config import get_backend_config
from app.db import get_db
from app.deps import get_client_ip, require_roles
from app.media import media_content_type
from app.models import EncryptedOriginal, Task, User
from app.schemas import RestoreRequest, RestoreTaskSummary
from app.security import decrypt_totp_secret, verify_totp_code
from shared.crypto import derive_kek_argon2id, iter_decrypted_chunks, unwrap_dek
from shared.enums import AuditAction, UserRole

router = APIRouter(prefix="/restore", tags=["restore"])


@router.get("/tasks", response_model=list[RestoreTaskSummary])
def list_restorable_tasks(
    _restorer: User = Depends(require_roles(UserRole.RESTORER)),
    db: Session = Depends(get_db),
) -> list[RestoreTaskSummary]:
    now = int(time.time())
    stmt = (
        select(Task, EncryptedOriginal, User.login)
        .join(EncryptedOriginal, EncryptedOriginal.task_id == Task.id)
        .outerjoin(User, User.id == Task.owner_id)
        .where(
            Task.original_deleted.is_(False),
            or_(
                EncryptedOriginal.delete_at.is_(None),
                EncryptedOriginal.delete_at > now,
            ),
        )
        .order_by(Task.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [
        RestoreTaskSummary(
            task_id=str(task.id),
            original_filename=task.original_filename,
            media_format=task.media_format,
            owner_login=owner_login,
            created_at=task.created_at,
            finished_at=task.finished_at,
            delete_at=orig.delete_at,
        )
        for task, orig, owner_login in rows
    ]


@router.post("/{task_id}")
def restore_original(
    task_id: uuid.UUID,
    payload: RestoreRequest,
    request: Request,
    restorer: User = Depends(require_roles(UserRole.RESTORER)),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    cfg = get_backend_config()
    ip = get_client_ip(request)
    now = int(time.time())

    task = db.get(Task, task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono zadania.",
        )

    orig = db.get(EncryptedOriginal, task_id)
    if (
        orig is None
        or task.original_deleted
        or (orig.delete_at is not None and orig.delete_at <= now)
        or not Path(orig.path).is_file()
    ):
        log_audit_event(
            db=db,
            action=AuditAction.ORIGINAL_RESTORE_DENIED,
            ip=ip,
            user_id=restorer.id,
            task_id=task_id,
            details={"reason": "retention_expired"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Okres retencji upłynął — zaszyfrowany oryginał i klucz zostały trwale usunięte.",
        )

    # Re-verify TOTP code (WF-26)
    totp_secret = decrypt_totp_secret(restorer.totp_secret, cfg.shared.server_master_key)
    if not verify_totp_code(totp_secret, payload.totp_code):
        log_audit_event(
            db=db,
            action=AuditAction.ORIGINAL_RESTORE_DENIED,
            ip=ip,
            user_id=restorer.id,
            task_id=task_id,
            details={"reason": "invalid_totp"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Nieprawidłowy 6-cyfrowy kod weryfikacyjny TOTP.",
        )

    # CRITICAL SECURITY RULE (WF-26 / NF-11):
    # ALWAYS derive KEK from payload.key_password supplied by the user — NEVER read RESTORER_KEY_PASSWORD from env!
    kek = derive_kek_argon2id(payload.key_password, orig.kdf_salt)
    try:
        dek = unwrap_dek(orig.wrapped_key, kek)
    except (InvalidTag, ValueError):
        log_audit_event(
            db=db,
            action=AuditAction.ORIGINAL_RESTORE_DENIED,
            ip=ip,
            user_id=restorer.id,
            task_id=task_id,
            details={"reason": "invalid_key_password"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Nieprawidłowe hasło klucza odszyfrowującego.",
        )

    # Eagerly verify decryption of first chunk before sending 200 OK headers
    enc_path = Path(orig.path)
    chunk_iter = iter_decrypted_chunks(enc_path, dek, orig.nonce, str(task.id))
    try:
        first_chunk = next(chunk_iter, b"")
    except (InvalidTag, ValueError):
        log_audit_event(
            db=db,
            action=AuditAction.ORIGINAL_RESTORE_DENIED,
            ip=ip,
            user_id=restorer.id,
            task_id=task_id,
            details={"reason": "decryption_integrity_error"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Błąd integralności podczas odszyfrowywania oryginału.",
        )

    log_audit_event(
        db=db,
        action=AuditAction.ORIGINAL_RESTORED,
        ip=ip,
        user_id=restorer.id,
        task_id=task_id,
        details={"sha256": orig.sha256, "filename": task.original_filename},
    )
    db.commit()

    def _stream() -> Iterator[bytes]:
        if first_chunk:
            yield first_chunk
        yield from chunk_iter

    ext = task.media_format or "bin"
    filename = task.original_filename or f"oryginal_{task.id}.{ext}"
    return StreamingResponse(
        _stream(),
        status_code=status.HTTP_200_OK,
        media_type=media_content_type(task.media_format),
        headers={
            "X-Content-SHA256": orig.sha256,
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
