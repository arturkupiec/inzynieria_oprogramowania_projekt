"""Tests for 2FA TOTP auth, lockout (5 attempts / 15 min), sliding session, cookies, and strict RBAC."""

from __future__ import annotations

import time
import uuid

from sqlalchemy import select

from app.models import AuditEvent, User, UserSession
from shared.enums import AuditAction, UserRole
from tests.conftest import ADMIN_CREDS, EDITOR_CREDS, RESTORER_CREDS, login_as, totp_now


def test_t01_login_requires_valid_totp(client, db_session):
    login, password, secret = EDITOR_CREDS

    # Missing TOTP -> 401, no session cookie
    r1 = client.post("/api/auth/login", json={"login": login, "password": password})
    assert r1.status_code == 401
    assert "rw_session" not in r1.cookies
    assert db_session.scalars(select(UserSession)).all() == []

    # Wrong 6-digit TOTP -> 401, no session cookie
    wrong_code = "000000" if totp_now(secret) != "000000" else "999999"
    r2 = client.post(
        "/api/auth/login",
        json={"login": login, "password": password, "totp_code": wrong_code},
    )
    assert r2.status_code == 401
    assert "rw_session" not in r2.cookies
    assert db_session.scalars(select(UserSession)).all() == []

    # Valid login + password + TOTP -> 200, HttpOnly + SameSite=strict cookie
    r3 = client.post(
        "/api/auth/login",
        json={"login": login, "password": password, "totp_code": totp_now(secret)},
    )
    assert r3.status_code == 200
    assert r3.json()["login"] == login
    assert r3.json()["role"] == "editor"
    set_cookie = r3.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie
    assert "samesite=strict" in set_cookie

    # /api/auth/me works
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["login"] == login


def test_cookie_secure_flag_enabled_by_config(client, monkeypatch):
    from shared.config import get_settings

    monkeypatch.setenv("COOKIE_SECURE", "true")
    get_settings.cache_clear()
    login, password, secret = EDITOR_CREDS
    r = client.post(
        "/api/auth/login",
        json={"login": login, "password": password, "totp_code": totp_now(secret)},
    )
    assert r.status_code == 200
    set_cookie = r.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie
    assert "secure" in set_cookie
    assert "samesite=strict" in set_cookie


def test_t02_five_failed_attempts_locks_account_15_min(client, db_session):
    login, password, secret = EDITOR_CREDS

    for attempt in range(1, 5):
        r = client.post(
            "/api/auth/login",
            json={"login": login, "password": "WrongPassword!", "totp_code": "123456"},
        )
        assert r.status_code == 401, f"attempt {attempt}"

    # 5th failed attempt locks account -> 423
    r5 = client.post(
        "/api/auth/login",
        json={"login": login, "password": "WrongPassword!", "totp_code": "123456"},
    )
    assert r5.status_code == 423
    assert "15 minut" in r5.json()["detail"].lower()

    # Even valid password + TOTP is rejected while locked
    r6 = client.post(
        "/api/auth/login",
        json={"login": login, "password": password, "totp_code": totp_now(secret)},
    )
    assert r6.status_code == 423

    db_session.expire_all()
    user = db_session.scalar(select(User).where(User.login == login))
    assert user is not None and user.locked_until is not None
    assert user.locked_until - int(time.time()) >= 850

    locked_events = db_session.scalars(
        select(AuditEvent).where(AuditEvent.action == AuditAction.ACCOUNT_LOCKED)
    ).all()
    assert len(locked_events) == 1


def test_session_idle_timeout_and_logout(client, db_session):
    login_as(client, EDITOR_CREDS)

    # Simulate 31 minutes of idle time
    sess = db_session.scalar(select(UserSession))
    assert sess is not None
    past = int(time.time()) - 1860
    sess.last_activity_at = past
    sess.expires_at = past
    db_session.commit()

    me = client.get("/api/auth/me")
    assert me.status_code == 401
    assert "wygasła" in me.json()["detail"].lower()

    # Log in again and explicitly log out
    login_as(client, EDITOR_CREDS)
    out = client.post("/api/auth/logout")
    assert out.status_code == 204
    assert client.get("/api/auth/me").status_code == 401

    logout_events = db_session.scalars(
        select(AuditEvent).where(AuditEvent.action == AuditAction.LOGOUT)
    ).all()
    assert len(logout_events) == 1


def test_strict_rbac_matrix(client):
    # 1. Editor permissions (PDF 6.1)
    login_as(client, EDITOR_CREDS)
    assert client.get("/api/tasks").status_code == 200
    assert client.get("/api/live").status_code == 200
    assert client.get("/api/reporters").status_code == 200
    assert client.get("/api/stats/global").status_code == 200
    assert client.get("/api/settings/retention").status_code == 200
    # Forbidden for editor:
    assert client.get("/api/users").status_code == 403
    assert client.put("/api/settings/retention", json={"default_retention_s": 60}).status_code == 403
    assert client.get("/api/restore/tasks").status_code == 403
    assert client.get("/api/audit").status_code == 403
    assert client.delete(f"/api/reporters/{uuid.uuid4()}").status_code == 403
    client.post("/api/auth/logout")

    # 2. Restorer permissions (PDF 6.1)
    login_as(client, RESTORER_CREDS)
    assert client.get("/api/restore/tasks").status_code == 200
    assert client.get("/api/audit").status_code == 200
    # Forbidden for restorer:
    assert client.get("/api/tasks").status_code == 403
    assert client.get("/api/live").status_code == 403
    assert client.get("/api/reporters").status_code == 403
    assert client.get("/api/users").status_code == 403
    assert client.get("/api/stats/global").status_code == 403
    assert client.put("/api/settings/retention", json={"default_retention_s": 60}).status_code == 403
    client.post("/api/auth/logout")

    # 3. Admin permissions (PDF 6.1)
    login_as(client, ADMIN_CREDS)
    assert client.get("/api/users").status_code == 200
    assert client.get("/api/reporters").status_code == 200
    assert client.get("/api/audit").status_code == 200
    assert client.get("/api/stats/global").status_code == 200
    assert client.put("/api/settings/retention", json={"default_retention_s": 120}).status_code == 200
    # Forbidden for admin:
    assert client.get("/api/tasks").status_code == 403
    assert client.get("/api/live").status_code == 403
    assert client.get("/api/restore/tasks").status_code == 403


def test_admin_user_lifecycle(client):
    login_as(client, ADMIN_CREDS)
    created = client.post(
        "/api/users",
        json={"login": "nowy_redaktor", "password": "StrongPassword!2026", "role": "editor"},
    )
    assert created.status_code == 201
    body = created.json()
    assert body["totp_secret"]
    assert body["otpauth_uri"].startswith("otpauth://totp/")
    uid = body["id"]

    # Update role & unlock
    patched = client.patch(f"/api/users/{uid}", json={"role": "restorer", "unlock": True})
    assert patched.status_code == 200
    assert patched.json()["role"] == UserRole.RESTORER.value

    # New user can log in using returned TOTP secret
    client.post("/api/auth/logout")
    login_as(client, ("nowy_redaktor", "StrongPassword!2026", body["totp_secret"]))
    assert client.get("/api/auth/me").json()["role"] == "restorer"
    client.post("/api/auth/logout")

    # Admin deletes user
    login_as(client, ADMIN_CREDS)
    deleted = client.delete(f"/api/users/{uid}")
    assert deleted.status_code == 204
