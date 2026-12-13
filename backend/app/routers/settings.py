"""Retention configuration endpoints (WF-28)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.db import get_db
from app.deps import get_client_ip, get_current_user, require_roles
from app.models import SystemSetting, User
from app.schemas import RetentionSettingsResponse, RetentionSettingsUpdateRequest
from shared.enums import AuditAction, UserRole

router = APIRouter(prefix="/settings", tags=["settings"])


def get_default_retention_s(db: Session) -> int:
    row = db.get(SystemSetting, 1)
    if row is None:
        row = SystemSetting(id=1, default_retention_s=86400, updated_at=int(time.time()))
        db.add(row)
        db.commit()
    return row.default_retention_s


@router.get("/retention", response_model=RetentionSettingsResponse)
def get_retention_settings(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RetentionSettingsResponse:
    row = db.get(SystemSetting, 1)
    if row is None:
        default_s = get_default_retention_s(db)
        row = db.get(SystemSetting, 1)
        return RetentionSettingsResponse(
            default_retention_s=default_s,
            updated_at=row.updated_at if row else None,
        )
    return RetentionSettingsResponse(
        default_retention_s=row.default_retention_s,
        updated_at=row.updated_at,
    )


@router.put("/retention", response_model=RetentionSettingsResponse)
def update_retention_settings(
    payload: RetentionSettingsUpdateRequest,
    request: Request,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> RetentionSettingsResponse:
    now = int(time.time())
    row = db.get(SystemSetting, 1)
    previous_s: int | None = None
    if row is None:
        row = SystemSetting(
            id=1,
            default_retention_s=payload.default_retention_s,
            updated_at=now,
            updated_by=admin.id,
        )
        db.add(row)
    else:
        previous_s = row.default_retention_s
        row.default_retention_s = payload.default_retention_s
        row.updated_at = now
        row.updated_by = admin.id

    log_audit_event(
        db=db,
        action=AuditAction.RETENTION_CONFIG_CHANGED,
        ip=get_client_ip(request),
        user_id=admin.id,
        details={
            "previous_retention_s": previous_s,
            "default_retention_s": payload.default_retention_s,
        },
    )
    db.commit()
    return RetentionSettingsResponse(
        default_retention_s=row.default_retention_s,
        updated_at=row.updated_at,
    )
