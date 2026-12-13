"""Authentication endpoints: 2FA (Argon2id + TOTP), lockout (5 attempts / 15 min), sessions (30 min idle)."""

from __future__ import annotations

import math
import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.audit import log_audit_event
from app.config import get_backend_config
from app.db import get_db
from app.deps import get_client_ip, get_current_session_and_user, get_current_user
from app.models import User, UserSession
from app.schemas import AuthMeResponse, LoginRequest
from app.security import (
    decrypt_totp_secret,
    generate_session_token,
    hash_session_token,
    verify_password,
    verify_totp_code,
)
from shared.enums import AuditAction

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=AuthMeResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthMeResponse:
    cfg = get_backend_config()
    ip = get_client_ip(request)
    now = int(time.time())

    user = db.scalar(select(User).where(User.login == payload.login.strip()))
    if user is None:
        log_audit_event(
            db=db,
            action=AuditAction.LOGIN_FAILED,
            ip=ip,
            user_id=None,
            details={"login": payload.login, "reason": "unknown_user"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nieprawidłowy login, hasło lub kod TOTP.",
        )

    # Check active lockout
    if user.locked_until is not None:
        if user.locked_until > now:
            remaining_min = max(1, math.ceil((user.locked_until - now) / 60))
            log_audit_event(
                db=db,
                action=AuditAction.LOGIN_FAILED,
                ip=ip,
                user_id=user.id,
                details={"reason": "account_locked", "locked_until": user.locked_until},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail=(
                    f"Konto jest zablokowane po 5 nieudanych próbach logowania. "
                    f"Spróbuj ponownie za ok. {remaining_min} min."
                ),
            )
        # Lockout period expired -> reset counter
        user.failed_attempts = 0
        user.locked_until = None

    password_ok = verify_password(user.password_hash, payload.password)
    totp_secret = decrypt_totp_secret(user.totp_secret, cfg.shared.server_master_key)
    totp_ok = verify_totp_code(totp_secret, payload.totp_code)

    if not password_ok or not totp_ok:
        user.failed_attempts += 1
        reason = "invalid_password" if not password_ok else (
            "missing_totp" if not payload.totp_code else "invalid_totp"
        )
        log_audit_event(
            db=db,
            action=AuditAction.LOGIN_FAILED,
            ip=ip,
            user_id=user.id,
            details={"reason": reason, "failed_attempts": user.failed_attempts},
        )
        if user.failed_attempts >= cfg.shared.max_login_attempts:
            user.locked_until = now + cfg.shared.lockout_duration_s
            log_audit_event(
                db=db,
                action=AuditAction.ACCOUNT_LOCKED,
                ip=ip,
                user_id=user.id,
                details={"locked_until": user.locked_until, "duration_s": cfg.shared.lockout_duration_s},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="Konto zostało zablokowane na 15 minut po 5 nieudanych próbach logowania.",
            )

        db.commit()
        if password_ok and not payload.totp_code:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Wymagany jest 6-cyfrowy kod weryfikacyjny TOTP.",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nieprawidłowy login, hasło lub kod TOTP.",
        )

    # Authentication succeeded (both password and 6-digit TOTP valid)
    user.failed_attempts = 0
    user.locked_until = None

    raw_token = generate_session_token()
    session_row = UserSession(
        user_id=user.id,
        token_hash=hash_session_token(raw_token),
        ip=ip,
        created_at=now,
        last_activity_at=now,
        expires_at=now + cfg.shared.session_idle_timeout_s,
    )
    db.add(session_row)
    log_audit_event(
        db=db,
        action=AuditAction.LOGIN_SUCCESS,
        ip=ip,
        user_id=user.id,
        details={"role": user.role.value},
    )
    db.commit()

    response.set_cookie(
        key=cfg.session_cookie_name,
        value=raw_token,
        httponly=True,
        secure=cfg.shared.cookie_secure,
        samesite="strict",
        path="/",
        max_age=cfg.shared.session_idle_timeout_s,
    )
    return AuthMeResponse(id=str(user.id), login=user.login, role=user.role)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    request: Request,
    response: Response,
    pair: tuple[UserSession, User] = Depends(get_current_session_and_user),
    db: Session = Depends(get_db),
) -> Response:
    cfg = get_backend_config()
    session_row, user = pair
    ip = get_client_ip(request)

    db.delete(session_row)
    log_audit_event(
        db=db,
        action=AuditAction.LOGOUT,
        ip=ip,
        user_id=user.id,
    )
    db.commit()

    response.delete_cookie(
        key=cfg.session_cookie_name,
        httponly=True,
        secure=cfg.shared.cookie_secure,
        samesite="strict",
        path="/",
    )
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get("/me", response_model=AuthMeResponse)
def get_me(user: User = Depends(get_current_user)) -> AuthMeResponse:
    return AuthMeResponse(id=str(user.id), login=user.login, role=user.role)
