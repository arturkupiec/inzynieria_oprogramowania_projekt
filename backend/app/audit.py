"""Immutable audit trail helper (WF-27)."""

from __future__ import annotations

import time
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.models import AuditEvent
from shared.enums import AuditAction


def log_audit_event(
    db: Session,
    action: AuditAction,
    ip: str,
    user_id: uuid.UUID | None = None,
    task_id: uuid.UUID | None = None,
    details: dict[str, Any] | None = None,
) -> AuditEvent:
    event = AuditEvent(
        user_id=user_id,
        action=action,
        task_id=task_id,
        timestamp=int(time.time()),
        ip=ip[:64] if ip else "0.0.0.0",
        details=details,
    )
    db.add(event)
    return event
