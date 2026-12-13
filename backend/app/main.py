"""FastAPI application entrypoint for ReportersWatch backend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_backend_config
from app.routers import audit, auth, health, live, reporters, restore, settings, stats, tasks, users
from shared.storage import ensure_storage_dirs


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = get_backend_config()
    ensure_storage_dirs(cfg.shared.storage_root)
    yield


def create_app() -> FastAPI:
    cfg = get_backend_config()
    app = FastAPI(
        title="ReportersWatch Anonymization API",
        version="1.0.0",
        description="Lokalne REST API systemu automatycznej anonimizacji materiałów wideo, audio i RTSP.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
        errors = exc.errors()
        parts: list[str] = []
        for err in errors[:5]:
            loc = ".".join(str(x) for x in err.get("loc", []) if x != "body")
            msg = err.get("msg", "nieprawidłowa wartość")
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail = "Nieprawidłowe dane wejściowe: " + "; ".join(parts) if parts else "Nieprawidłowe dane wejściowe."
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": detail},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(_request: Request, exc: StarletteHTTPException):
        detail = exc.detail
        if not isinstance(detail, str):
            detail = "Wystąpił błąd przetwarzania żądania."
        elif detail == "Not Found":
            detail = "Nie znaleziono żądanego zasobu."
        elif detail == "Method Not Allowed":
            detail = "Niedozwolona metoda HTTP dla tego zasobu."
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": detail},
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, _exc: Exception):
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Wystąpił wewnętrzny błąd serwera."},
        )

    api_prefix = "/api"
    for r in (
        health.router,
        auth.router,
        users.router,
        settings.router,
        reporters.router,
        tasks.router,
        live.router,
        restore.router,
        audit.router,
        stats.router,
    ):
        app.include_router(r, prefix=api_prefix)

    return app


app = create_app()
