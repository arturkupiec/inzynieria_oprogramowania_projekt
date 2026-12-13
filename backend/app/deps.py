"""FastAPI dependencies for authentication, sliding sessions, and strict RBAC."""

from __future__ import annotations

import time
from collections.abc import Callable

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_backend_config
from app.db import get_db
from app.models import User, UserSession
from app.security import hash_session_token
from shared.enums import UserRole


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first[:64]
    if request.client and request.client.host:
        return request.client.host[:64]
    return "127.0.0.1"


def get_current_session_and_user(
    request: Request,
    db: Session = Depends(get_db),
) -> tuple[UserSession, User]:
    cfg = get_backend_config()
    token = request.cookies.get(cfg.session_cookie_name)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Brak aktywnej sesji. Zaloguj się ponownie.",
        )

    token_hash = hash_session_token(token)
    session_row = db.scalar(select(UserSession).where(UserSession.token_hash == token_hash))
    if session_row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sesja jest nieprawidłowa lub została zakończona. Zaloguj się ponownie.",
        )

    now = int(time.time())
    idle_limit = cfg.shared.session_idle_timeout_s
    if session_row.expires_at <= now or (now - session_row.last_activity_at) > idle_limit:
        db.delete(session_row)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sesja wygasła z powodu bezczynności (30 min). Zaloguj się ponownie.",
        )

    user = db.get(User, session_row.user_id)
    if user is None:
        db.delete(session_row)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Konto użytkownika nie istnieje. Zaloguj się ponownie.",
        )

    # Sliding idle timeout update
    session_row.last_activity_at = now
    session_row.expires_at = now + idle_limit
    db.commit()
    return session_row, user


def get_current_user(
    pair: tuple[UserSession, User] = Depends(get_current_session_and_user),
) -> User:
    return pair[1]


def require_roles(*allowed_roles: UserRole) -> Callable[[User], User]:
    allowed = set(allowed_roles)

    def _checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Brak uprawnień do wykonania tej operacji dla przypisanej roli.",
            )
        return user

    return _checker
