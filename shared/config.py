"""Shared runtime configuration with automatic CPU fallback."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _cuda_available() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_device() -> str:
    """Return 'cuda' only when DEVICE=cuda and CUDA is actually available; otherwise 'cpu'."""
    requested = os.getenv("DEVICE", "cpu").strip().lower()
    if requested == "cuda" and _cuda_available():
        return "cuda"
    return "cpu"


def _decode_master_key(raw: str) -> bytes:
    if not raw:
        return b"\x00" * 32
    try:
        decoded = base64.b64decode(raw.encode("ascii"), validate=True)
        if len(decoded) == 32:
            return decoded
    except Exception:
        pass
    raw_bytes = raw.encode("utf-8")
    if len(raw_bytes) >= 32:
        return raw_bytes[:32]
    return raw_bytes.ljust(32, b"\x00")


@dataclass(frozen=True)
class Settings:
    device: str
    database_url: str
    redis_url: str
    celery_broker_url: str
    celery_result_backend: str
    storage_root: Path
    server_master_key: bytes
    restorer_key_password: str
    cookie_secure: bool
    session_idle_timeout_s: int
    max_login_attempts: int
    lockout_duration_s: int
    live_service_url: str
    rtsp_public_base: str
    mediamtx_rtsp_url: str
    live_buffer_seconds: int
    live_max_latency_seconds: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        device=get_device(),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://rw:rw_secret_change_me@postgres:5432/reporterswatch",
        ),
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        celery_broker_url=os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0"),
        celery_result_backend=os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/1"),
        storage_root=Path(os.getenv("STORAGE_ROOT", "/data/storage")),
        server_master_key=_decode_master_key(os.getenv("SERVER_MASTER_KEY", "")),
        restorer_key_password=os.getenv("RESTORER_KEY_PASSWORD", "change_me_restorer_key_password"),
        cookie_secure=os.getenv("COOKIE_SECURE", "true").strip().lower() not in {"0", "false", "no"},
        session_idle_timeout_s=int(os.getenv("SESSION_IDLE_TIMEOUT_S", "1800")),
        max_login_attempts=int(os.getenv("MAX_LOGIN_ATTEMPTS", "5")),
        lockout_duration_s=int(os.getenv("LOCKOUT_DURATION_S", "900")),
        live_service_url=os.getenv("LIVE_SERVICE_URL", "http://live:8080"),
        rtsp_public_base=os.getenv("RTSP_PUBLIC_BASE", "rtsp://localhost:8554"),
        mediamtx_rtsp_url=os.getenv("MEDIAMTX_RTSP_URL", "rtsp://mediamtx:8554"),
        live_buffer_seconds=int(os.getenv("LIVE_BUFFER_SECONDS", "10")),
        live_max_latency_seconds=int(os.getenv("LIVE_MAX_LATENCY_SECONDS", "15")),
    )
