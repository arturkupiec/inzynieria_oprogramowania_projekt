"""Health endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from shared.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "device": settings.device}
