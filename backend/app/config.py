"""Backend configuration extending shared.config."""

from __future__ import annotations

import os
from dataclasses import dataclass

from shared.config import Settings, get_settings


@dataclass(frozen=True)
class BootstrapAccount:
    login: str
    password: str
    totp_secret: str
    role: str


@dataclass(frozen=True)
class BackendConfig:
    shared: Settings
    session_cookie_name: str
    totp_issuer: str
    celery_dispatch_enabled: bool
    reporter_extraction_mode: str  # "auto" | "celery" | "local"
    reporter_rpc_timeout_s: int
    cors_origins: tuple[str, ...]
    bootstrap_accounts: tuple[BootstrapAccount, ...]


def get_backend_config() -> BackendConfig:
    shared_settings = get_settings()
    cors_raw = os.getenv("CORS_ORIGINS", "https://localhost,http://localhost:5173,http://localhost:3000")
    cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())

    bootstrap_accounts = (
        BootstrapAccount(
            login=os.getenv("BOOTSTRAP_ADMIN_LOGIN", "admin"),
            password=os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "Admin!ChangeMe2026"),
            totp_secret=os.getenv("BOOTSTRAP_ADMIN_TOTP_SECRET", "JBSWY3DPEHPK3PXP"),
            role="admin",
        ),
        BootstrapAccount(
            login=os.getenv("BOOTSTRAP_EDITOR_LOGIN", "redaktor"),
            password=os.getenv("BOOTSTRAP_EDITOR_PASSWORD", "Redaktor!ChangeMe2026"),
            totp_secret=os.getenv("BOOTSTRAP_EDITOR_TOTP_SECRET", "KRSXG5CTMVRXEZLU"),
            role="editor",
        ),
        BootstrapAccount(
            login=os.getenv("BOOTSTRAP_RESTORER_LOGIN", "uprawniony"),
            password=os.getenv("BOOTSTRAP_RESTORER_PASSWORD", "Uprawniony!ChangeMe2026"),
            totp_secret=os.getenv("BOOTSTRAP_RESTORER_TOTP_SECRET", "MFRGGZDFMZTWQ2LK"),
            role="restorer",
        ),
    )

    return BackendConfig(
        shared=shared_settings,
        session_cookie_name=os.getenv("SESSION_COOKIE_NAME", "rw_session"),
        totp_issuer=os.getenv("TOTP_ISSUER", "ReportersWatch"),
        celery_dispatch_enabled=os.getenv("CELERY_DISPATCH_ENABLED", "true").strip().lower()
        not in {"0", "false", "no"},
        reporter_extraction_mode=os.getenv("REPORTER_EXTRACTION_MODE", "auto").strip().lower(),
        reporter_rpc_timeout_s=int(os.getenv("REPORTER_RPC_TIMEOUT_S", "60")),
        cors_origins=cors_origins,
        bootstrap_accounts=bootstrap_accounts,
    )
