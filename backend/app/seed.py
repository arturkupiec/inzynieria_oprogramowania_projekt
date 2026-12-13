"""Idempotent database seed: default retention (86400 s) and bootstrap accounts."""

from __future__ import annotations

import time

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_backend_config
from app.db import get_session_factory
from app.models import SystemSetting, User
from app.security import encrypt_totp_secret, hash_password
from shared.enums import UserRole
from shared.storage import ensure_storage_dirs


def seed_database(db: Session) -> dict[str, int]:
    """Ensure default system_settings row exists and seed bootstrap users if users table is empty."""
    cfg = get_backend_config()
    ensure_storage_dirs(cfg.shared.storage_root)

    created_settings = 0
    settings_row = db.get(SystemSetting, 1)
    if settings_row is None:
        settings_row = SystemSetting(
            id=1,
            default_retention_s=86400,
            updated_at=int(time.time()),
            updated_by=None,
        )
        db.add(settings_row)
        created_settings = 1

    created_users = 0
    existing_users_count = db.scalar(select(func.count()).select_from(User)) or 0
    if existing_users_count == 0:
        for acct in cfg.bootstrap_accounts:
            user = User(
                login=acct.login,
                password_hash=hash_password(acct.password),
                totp_secret=encrypt_totp_secret(acct.totp_secret, cfg.shared.server_master_key),
                role=UserRole(acct.role),
                failed_attempts=0,
                locked_until=None,
                created_at=int(time.time()),
            )
            db.add(user)
            created_users += 1

    db.commit()
    return {"settings_created": created_settings, "users_created": created_users}


def main() -> None:
    session_factory = get_session_factory()
    with session_factory() as db:
        result = seed_database(db)
        print(
            f"Seed zakończony: utworzono ustawienia={result['settings_created']}, "
            f"konta={result['users_created']}"
        )


if __name__ == "__main__":
    main()
