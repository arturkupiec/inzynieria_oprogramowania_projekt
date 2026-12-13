"""User account and role management endpoints (Admin only, PDF 6.1)."""

from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.config import get_backend_config
from app.db import get_db
from app.deps import get_client_ip, require_roles
from app.models import ReporterProfile, User
from app.schemas import (
    UserCreatedResponse,
    UserCreateRequest,
    UserResponse,
    UserUpdateRequest,
)
from app.security import (
    build_otpauth_uri,
    encrypt_totp_secret,
    generate_totp_secret,
    hash_password,
)
from shared.enums import AuditAction, UserRole

router = APIRouter(prefix="/users", tags=["users"])


def _to_user_response(u: User) -> UserResponse:
    return UserResponse(
        id=str(u.id),
        login=u.login,
        role=u.role,
        failed_attempts=u.failed_attempts,
        locked_until=u.locked_until,
        created_at=u.created_at,
    )


@router.get("", response_model=list[UserResponse])
def list_users(
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> list[UserResponse]:
    users = db.scalars(select(User).order_by(User.created_at.asc())).all()
    return [_to_user_response(u) for u in users]


@router.post("", response_model=UserCreatedResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreateRequest,
    request: Request,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> UserCreatedResponse:
    cfg = get_backend_config()
    existing = db.scalar(select(User).where(User.login == payload.login))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Użytkownik o podanym loginie już istnieje.",
        )

    totp_secret = generate_totp_secret()
    otpauth_uri = build_otpauth_uri(totp_secret, payload.login, issuer=cfg.totp_issuer)

    user = User(
        login=payload.login,
        password_hash=hash_password(payload.password),
        totp_secret=encrypt_totp_secret(totp_secret, cfg.shared.server_master_key),
        role=payload.role,
        failed_attempts=0,
        locked_until=None,
        created_at=int(time.time()),
    )
    db.add(user)
    db.flush()

    log_audit_event(
        db=db,
        action=AuditAction.USER_CREATED,
        ip=get_client_ip(request),
        user_id=admin.id,
        details={"created_user_id": str(user.id), "login": user.login, "role": user.role.value},
    )
    db.commit()

    return UserCreatedResponse(
        id=str(user.id),
        login=user.login,
        role=user.role,
        failed_attempts=user.failed_attempts,
        locked_until=user.locked_until,
        created_at=user.created_at,
        totp_secret=totp_secret,
        otpauth_uri=otpauth_uri,
    )


@router.patch("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: uuid.UUID,
    payload: UserUpdateRequest,
    request: Request,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> UserResponse:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono użytkownika.",
        )

    changes: dict[str, object] = {"target_user_id": str(user.id)}
    if payload.role is not None:
        if user.id == admin.id and payload.role != UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Administrator nie może odebrać sobie roli administratora.",
            )
        user.role = payload.role
        changes["role"] = payload.role.value

    if payload.unlock:
        user.failed_attempts = 0
        user.locked_until = None
        changes["unlocked"] = True

    if payload.password is not None:
        user.password_hash = hash_password(payload.password)
        changes["password_changed"] = True

    log_audit_event(
        db=db,
        action=AuditAction.USER_UPDATED,
        ip=get_client_ip(request),
        user_id=admin.id,
        details=changes,
    )
    db.commit()
    return _to_user_response(user)


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: uuid.UUID,
    request: Request,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> Response:
    if user_id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nie można usunąć aktualnie zalogowanego konta administratora.",
        )

    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono użytkownika.",
        )

    reporter_refs = (
        db.scalar(
            select(func.count()).select_from(ReporterProfile).where(ReporterProfile.created_by == user.id)
        )
        or 0
    )
    if reporter_refs > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Nie można usunąć użytkownika powiązanego z istniejącymi profilami reporterów.",
        )

    deleted_login = user.login
    deleted_role = user.role.value
    db.delete(user)
    log_audit_event(
        db=db,
        action=AuditAction.USER_DELETED,
        ip=get_client_ip(request),
        user_id=admin.id,
        details={"deleted_user_id": str(user_id), "login": deleted_login, "role": deleted_role},
    )
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
