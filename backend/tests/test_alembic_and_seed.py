"""Tests for Alembic initial migration contract, seed idempotency, and Celery Beat schedule."""

from __future__ import annotations

from pathlib import Path

from app.celery_app import celery_app
from app.models import SystemSetting, User
from app.seed import seed_database
from sqlalchemy import func, select


def test_alembic_initial_schema_defines_all_tables_and_audit_trigger():
    migration_path = (
        Path(__file__).resolve().parents[1] / "alembic" / "versions" / "0001_initial_schema.py"
    )
    sql_src = migration_path.read_text(encoding="utf-8")

    expected_tables = [
        "users",
        "sessions",
        "system_settings",
        "reporter_profiles",
        "tasks",
        "encrypted_originals",
        "tracks",
        "speech_segments",
        "audit_events",
        "task_stats",
    ]
    for tbl in expected_tables:
        assert f"CREATE TABLE IF NOT EXISTS {tbl}" in sql_src

    assert "prevent_audit_modification()" in sql_src
    assert "trg_audit_no_update" in sql_src
    assert "trg_audit_no_delete" in sql_src
    assert "BEFORE UPDATE ON audit_events" in sql_src
    assert "BEFORE DELETE ON audit_events" in sql_src


def test_seed_is_idempotent(db_session):
    # Already seeded by fixture -> second call creates 0 records
    res = seed_database(db_session)
    assert res["settings_created"] == 0
    assert res["users_created"] == 0

    setting = db_session.get(SystemSetting, 1)
    assert setting is not None and setting.default_retention_s == 86400
    assert db_session.scalar(select(func.count()).select_from(User)) == 3


def test_celery_beat_retention_schedule():
    schedule = celery_app.conf.beat_schedule
    assert "retention-sweep-every-5s" in schedule
    entry = schedule["retention-sweep-every-5s"]
    assert entry["task"] == "backend.run_retention_sweep"
    assert entry["schedule"] == 5.0


def test_celery_finalize_preview_and_mark_failed(client, db_session, env_setup):
    import uuid
    from app.models import Task, TaskStats
    from app.tasks import finalize_preview, mark_failed
    from shared.config import get_settings
    from shared.enums import TaskStatus
    from shared.storage import preview_file_path, work_dir_path
    from tests.conftest import EDITOR_CREDS, login_as, make_valid_mp4

    login_as(client, EDITOR_CREDS)
    r = client.post(
        "/api/tasks",
        files={"file": ("sample.mp4", make_valid_mp4(duration_s=10.0), "video/mp4")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
    )
    assert r.status_code == 201
    tid = r.json()["id"]

    settings = get_settings()
    wdir = work_dir_path(tid, root=settings.storage_root)
    wdir.mkdir(parents=True, exist_ok=True)
    vpath = wdir / "video_anon.mp4"
    vpath.write_bytes(b"ANON_VIDEO_DATA")

    res = finalize_preview(
        [
            {
                "task_id": tid,
                "video_path": str(vpath),
                "faces": 4,
                "plates": 1,
                "texts": 2,
                "frames": 300,
                "fps": 30.0,
                "processing_s": 5.0,
            },
            {
                "task_id": tid,
                "audio_path": "",
                "words_removed": 6,
                "processing_s": 4.0,
            },
        ],
        tid,
    )
    assert res["status"] == "review"
    assert preview_file_path(tid, "mp4", root=settings.storage_root).is_file()
    assert not wdir.exists()

    db_session.expire_all()
    task = db_session.get(Task, uuid.UUID(tid))
    stats = db_session.get(TaskStats, uuid.UUID(tid))
    assert task is not None and task.status == TaskStatus.REVIEW and task.progress_pct == 100
    assert stats is not None and stats.faces == 4 and stats.words_removed == 6 and stats.rtf == 0.5

    # mark_failed wipes processing_wrapped_key and sets Polish error message
    fail_res = mark_failed(tid, "Uszkodzony strumień wideo.")
    assert fail_res["status"] == "failed"
    db_session.expire_all()
    task_failed = db_session.get(Task, uuid.UUID(tid))
    assert task_failed is not None
    assert task_failed.status == TaskStatus.FAILED
    assert task_failed.processing_wrapped_key is None
    assert task_failed.error_message == "Uszkodzony strumień wideo."

