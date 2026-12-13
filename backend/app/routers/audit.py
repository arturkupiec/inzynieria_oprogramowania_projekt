"""Read-only immutable audit log endpoint (Admin and Restorer, PDF 6.1, WF-27)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import require_roles
from app.models import AuditEvent, User
from app.schemas import AuditEventResponse, AuditListResponse
from shared.enums import AuditAction, UserRole

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("", response_model=AuditListResponse)
def list_audit_events(
    action: AuditAction | None = Query(default=None),
    user_id: uuid.UUID | None = Query(default=None),
    task_id: uuid.UUID | None = Query(default=None),
    from_ts: int | None = Query(default=None),
    to_ts: int | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    _user: User = Depends(require_roles(UserRole.ADMIN, UserRole.RESTORER)),
    db: Session = Depends(get_db),
) -> AuditListResponse:
    filters = []
    if action is not None:
        filters.append(AuditEvent.action == action)
    if user_id is not None:
        filters.append(AuditEvent.user_id == user_id)
    if task_id is not None:
        filters.append(AuditEvent.task_id == task_id)
    if from_ts is not None:
        filters.append(AuditEvent.timestamp >= from_ts)
    if to_ts is not None:
        filters.append(AuditEvent.timestamp <= to_ts)

    total = db.scalar(select(func.count()).select_from(AuditEvent).where(*filters)) or 0

    stmt = (
        select(AuditEvent, User.login)
        .outerjoin(User, User.id == AuditEvent.user_id)
        .where(*filters)
        .order_by(AuditEvent.timestamp.desc(), AuditEvent.id.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = db.execute(stmt).all()

    items = [
        AuditEventResponse(
            id=str(ev.id),
            user_id=str(ev.user_id) if ev.user_id else None,
            user_login=login,
            action=ev.action,
            task_id=str(ev.task_id) if ev.task_id else None,
            timestamp=ev.timestamp,
            ip=ev.ip,
            details=ev.details,
        )
        for ev, login in rows
    ]
    return AuditListResponse(items=items, total=total, limit=limit, offset=offset)
