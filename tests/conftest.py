"""Shared pytest configuration, sys.path wiring, synthetic media fixtures, and isolated backend test harness."""

from __future__ import annotations

import base64
import sys
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra_path in (
    REPO_ROOT,
    REPO_ROOT / "backend",
    REPO_ROOT / "workers" / "video",
    REPO_ROOT / "workers" / "audio",
    REPO_ROOT / "live",
):
    path_str = str(extra_path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from tests.fixtures.generate_samples import SampleSuite, generate_all_samples  # noqa: E402


@pytest.fixture(scope="session")
def sample_suite(tmp_path_factory: pytest.TempPathFactory) -> SampleSuite:
    """Generate the full local synthetic sample set (MP4/MOV/MP3/WAV/PNG + adversarial files) once per session."""
    samples_dir = tmp_path_factory.mktemp("rw_synthetic_samples")
    return generate_all_samples(samples_dir)


@dataclass
class BackendTestHarness:
    client: Any
    engine: Any
    session_factory: Any
    storage_root: Path
    master_key_b64: str
    restorer_key_password: str
    accounts: dict[str, dict[str, str]]


def _install_sqlite_audit_immutability_triggers(engine: Any) -> None:
    """Mirror PostgreSQL `prevent_audit_modification()` triggers on SQLite test databases (WF-27)."""
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as conn:
        conn.exec_driver_sql(
            """
            CREATE TRIGGER IF NOT EXISTS trg_audit_no_update
            BEFORE UPDATE ON audit_events
            BEGIN
                SELECT RAISE(ABORT, 'Dziennik audytu jest niezmienny (operacja UPDATE zabroniona)');
            END;
            """
        )
        conn.exec_driver_sql(
            """
            CREATE TRIGGER IF NOT EXISTS trg_audit_no_delete
            BEFORE DELETE ON audit_events
            BEGIN
                SELECT RAISE(ABORT, 'Dziennik audytu jest niezmienny (operacja DELETE zabroniona)');
            END;
            """
        )


@pytest.fixture()
def backend_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[BackendTestHarness, None, None]:
    """Spin up an isolated FastAPI TestClient + seeded database + AES-256-GCM storage root."""
    from fastapi.testclient import TestClient

    import shared.config as shared_config
    from app.db import Base, configure_database, get_session_factory
    from app.main import create_app
    from app.seed import seed_database
    from shared.storage import ensure_storage_dirs

    storage_root = tmp_path / "storage"
    db_file = tmp_path / "test_reporterswatch.sqlite3"
    db_url = f"sqlite:///{db_file}"
    master_key_b64 = base64.b64encode(b"R" * 32).decode("ascii")
    restorer_pw = "Restorer!MasterKeyPassword2026"

    accounts = {
        "admin": {
            "login": "admin",
            "password": "Admin!ChangeMe2026",
            "totp_secret": "JBSWY3DPEHPK3PXP",
            "role": "admin",
        },
        "editor": {
            "login": "redaktor",
            "password": "Redaktor!ChangeMe2026",
            "totp_secret": "KRSXG5CTMVRXEZLU",
            "role": "editor",
        },
        "restorer": {
            "login": "uprawniony",
            "password": "Uprawniony!ChangeMe2026",
            "totp_secret": "MFRGGZDFMZTWQ2LK",
            "role": "restorer",
        },
    }

    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("SERVER_MASTER_KEY", master_key_b64)
    monkeypatch.setenv("RESTORER_KEY_PASSWORD", restorer_pw)
    monkeypatch.setenv("COOKIE_SECURE", "false")
    monkeypatch.setenv("SESSION_IDLE_TIMEOUT_S", "1800")
    monkeypatch.setenv("MAX_LOGIN_ATTEMPTS", "5")
    monkeypatch.setenv("LOCKOUT_DURATION_S", "900")
    monkeypatch.setenv("CELERY_DISPATCH_ENABLED", "false")
    monkeypatch.setenv("REPORTER_EXTRACTION_MODE", "local")
    monkeypatch.setenv("BOOTSTRAP_ADMIN_LOGIN", accounts["admin"]["login"])
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", accounts["admin"]["password"])
    monkeypatch.setenv("BOOTSTRAP_ADMIN_TOTP_SECRET", accounts["admin"]["totp_secret"])
    monkeypatch.setenv("BOOTSTRAP_EDITOR_LOGIN", accounts["editor"]["login"])
    monkeypatch.setenv("BOOTSTRAP_EDITOR_PASSWORD", accounts["editor"]["password"])
    monkeypatch.setenv("BOOTSTRAP_EDITOR_TOTP_SECRET", accounts["editor"]["totp_secret"])
    monkeypatch.setenv("BOOTSTRAP_RESTORER_LOGIN", accounts["restorer"]["login"])
    monkeypatch.setenv("BOOTSTRAP_RESTORER_PASSWORD", accounts["restorer"]["password"])
    monkeypatch.setenv("BOOTSTRAP_RESTORER_TOTP_SECRET", accounts["restorer"]["totp_secret"])

    shared_config.get_settings.cache_clear()
    ensure_storage_dirs(storage_root)
    engine = configure_database(db_url)
    Base.metadata.create_all(bind=engine)
    _install_sqlite_audit_immutability_triggers(engine)

    session_factory = get_session_factory()
    with session_factory() as db:
        seed_database(db)

    app = create_app()
    with TestClient(app) as client:
        yield BackendTestHarness(
            client=client,
            engine=engine,
            session_factory=session_factory,
            storage_root=storage_root,
            master_key_b64=master_key_b64,
            restorer_key_password=restorer_pw,
            accounts=accounts,
        )

    engine.dispose()
    shared_config.get_settings.cache_clear()
