"""Tests for original restoration (T-15) and retention crypto-shredding sweep (T-16, T-17)."""

from __future__ import annotations

import hashlib
import time
import uuid
from pathlib import Path

from sqlalchemy import select

from app.models import AuditEvent, EncryptedOriginal, SpeechSegment, Task, Track
from app.security import encrypt_text_field
from app.tasks import run_retention_sweep_once
from shared.config import get_settings
from shared.enums import AuditAction, SpeechAction, TaskStatus, TrackCategory, TrackSource
from shared.storage import output_file_path, preview_file_path
from tests.conftest import (
    ADMIN_CREDS,
    EDITOR_CREDS,
    RESTORER_CREDS,
    TEST_RESTORER_PASSWORD,
    login_as,
    make_valid_mp4,
    totp_now,
)


def test_t15_t16_restore_and_retention_crypto_shredding(client, db_session, env_setup, monkeypatch):
    # Editor uploads a video with short 5s retention
    login_as(client, EDITOR_CREDS)
    mp4_bytes = make_valid_mp4(width=1280, height=720, fps=30.0, duration_s=8.0)
    expected_sha256 = hashlib.sha256(mp4_bytes).hexdigest()

    r_up = client.post(
        "/api/tasks",
        files={"file": ("dowod.mp4", mp4_bytes, "video/mp4")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true", "retention_s": "5"},
    )
    assert r_up.status_code == 201
    tid = uuid.UUID(r_up.json()["id"])

    # Editor cannot restore original (403)
    r_ed_deny = client.post(
        f"/api/restore/{tid}",
        json={"key_password": TEST_RESTORER_PASSWORD, "totp_code": totp_now(EDITOR_CREDS[2])},
    )
    assert r_ed_deny.status_code == 403

    # Admin cannot restore original (403)
    client.post("/api/auth/logout")
    login_as(client, ADMIN_CREDS)
    r_adm_deny = client.post(
        f"/api/restore/{tid}",
        json={"key_password": TEST_RESTORER_PASSWORD, "totp_code": totp_now(ADMIN_CREDS[2])},
    )
    assert r_adm_deny.status_code == 403

    # Switch to Restorer
    client.post("/api/auth/logout")
    login_as(client, RESTORER_CREDS)

    # Task appears in /api/restore/tasks
    restorable = client.get("/api/restore/tasks")
    assert restorable.status_code == 200
    assert any(item["task_id"] == str(tid) for item in restorable.json())

    # Wrong TOTP -> 403 + original_restore_denied audit event
    wrong_totp = "000000" if totp_now(RESTORER_CREDS[2]) != "000000" else "999999"
    r_bad_totp = client.post(
        f"/api/restore/{tid}",
        json={"key_password": TEST_RESTORER_PASSWORD, "totp_code": wrong_totp},
    )
    assert r_bad_totp.status_code == 403

    # Wrong key_password -> 403 + original_restore_denied audit event
    r_bad_pw = client.post(
        f"/api/restore/{tid}",
        json={"key_password": "TotallyWrongKeyPassword", "totp_code": totp_now(RESTORER_CREDS[2])},
    )
    assert r_bad_pw.status_code == 403

    # CRITICAL CHECK: mutate RESTORER_KEY_PASSWORD in env to prove restore NEVER reads env password!
    monkeypatch.setenv("RESTORER_KEY_PASSWORD", "DIFFERENT_ENV_PASSWORD_SHOULD_BE_IGNORED")
    get_settings.cache_clear()

    # Passing the env password fails, while passing the true key_password succeeds!
    r_env_pw = client.post(
        f"/api/restore/{tid}",
        json={
            "key_password": "DIFFERENT_ENV_PASSWORD_SHOULD_BE_IGNORED",
            "totp_code": totp_now(RESTORER_CREDS[2]),
        },
    )
    assert r_env_pw.status_code == 403

    r_ok = client.post(
        f"/api/restore/{tid}",
        json={"key_password": TEST_RESTORER_PASSWORD, "totp_code": totp_now(RESTORER_CREDS[2])},
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["x-content-sha256"] == expected_sha256
    assert r_ok.content == mp4_bytes
    assert hashlib.sha256(r_ok.content).hexdigest() == expected_sha256

    # Verify ORIGINAL_RESTORED logged in audit_events
    restored_events = db_session.scalars(
        select(AuditEvent).where(
            AuditEvent.task_id == tid, AuditEvent.action == AuditAction.ORIGINAL_RESTORED
        )
    ).all()
    assert len(restored_events) == 1

    # --- T-16: Retention expiry + crypto-shredding sweep ---
    settings = get_settings()
    orig = db_session.get(EncryptedOriginal, tid)
    task = db_session.get(Task, tid)
    assert orig is not None and task is not None
    enc_path = Path(orig.path)
    prev_path = preview_file_path(str(tid), "mp4", root=settings.storage_root)
    out_path = output_file_path(str(tid), "mp4", root=settings.storage_root)
    prev_path.write_bytes(b"preview-data")
    out_path.write_bytes(b"approved-output-data")

    db_session.add(
        Track(
            task_id=tid,
            category=TrackCategory.FACE,
            pseudonym="Osoba 1",
            boxes=[[0, 10, 10, 50, 50]],
            source=TrackSource.AUTO,
            enabled=True,
        )
    )
    db_session.add(
        SpeechSegment(
            task_id=tid,
            speaker="Osoba 1",
            start_ms=0,
            end_ms=500,
            text_encrypted=encrypt_text_field("tajny tekst", settings.server_master_key),
            action=SpeechAction.BEEP,
            source=TrackSource.AUTO,
        )
    )
    task.status = TaskStatus.APPROVED
    orig.delete_at = int(time.time()) - 1  # already expired
    db_session.commit()

    purged = run_retention_sweep_once(db_session, storage_root=settings.storage_root)
    assert purged == 1

    db_session.expire_all()
    assert not enc_path.exists()
    assert not prev_path.exists()
    assert out_path.exists()  # approved output remains until editor deletes task
    assert db_session.get(EncryptedOriginal, tid) is None
    assert db_session.scalars(select(Track).where(Track.task_id == tid)).all() == []
    assert db_session.scalars(select(SpeechSegment).where(SpeechSegment.task_id == tid)).all() == []

    task_after = db_session.get(Task, tid)
    assert task_after is not None and task_after.original_deleted is True
    assert task_after.processing_wrapped_key is None

    purged_events = db_session.scalars(
        select(AuditEvent).where(
            AuditEvent.task_id == tid, AuditEvent.action == AuditAction.RETENTION_PURGED
        )
    ).all()
    assert len(purged_events) == 1

    # Attempt to restore after retention expired -> 410 Gone
    r_gone = client.post(
        f"/api/restore/{tid}",
        json={"key_password": TEST_RESTORER_PASSWORD, "totp_code": totp_now(RESTORER_CREDS[2])},
    )
    assert r_gone.status_code == 410
