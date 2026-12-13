"""FastAPI HTTP control plane for ReportersWatch Live RTSP service (port 8080).

Contract (`docs/contracts/celery_tasks.md`):
- GET  /health
- POST /streams/start             -> 201
- POST /streams/{task_id}/stop    -> 200 (TaskStats)
- GET  /streams/{task_id}/status  -> 200 (running, failsafe_active, failsafe_reason, latency_ms, fps, buffer_fill_s)
- GET  /streams                   -> 200 (active streams list)
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from live.manager import LiveStreamManager, StreamAlreadyRunningError, StreamNotFoundError
from live.schemas import (
    HealthResponse,
    StartStreamRequest,
    StartStreamResponse,
    StreamStatusResponse,
    TaskStatsResponse,
)
from shared.config import get_device


def create_app(manager: LiveStreamManager | None = None) -> FastAPI:
    stream_manager = manager or LiveStreamManager()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.manager = stream_manager
        try:
            yield
        finally:
            stream_manager.shutdown_all()

    application = FastAPI(
        title="ReportersWatch Live RTSP Service",
        version="1.0.0",
        description="Moduł anonimizacji transmisji na żywo RTSP z buforem 10 s i trybem awaryjnym fail-safe.",
        lifespan=lifespan,
    )
    application.state.manager = stream_manager

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del request
        messages: list[str] = []
        for err in exc.errors():
            msg = str(err.get("msg", "Błąd walidacji danych wejściowych."))
            if msg.startswith("Value error, "):
                msg = msg[len("Value error, ") :]
            messages.append(msg)
        detail = "; ".join(messages) if messages else "Nieprawidłowe parametry żądania."
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": detail},
        )

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", device=get_device())

    @application.get("/streams", response_model=list[StreamStatusResponse])
    async def list_streams() -> list[StreamStatusResponse]:
        return stream_manager.list_statuses()

    @application.post(
        "/streams/start",
        response_model=StartStreamResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def start_stream(payload: StartStreamRequest) -> StartStreamResponse:
        try:
            return stream_manager.start_stream(payload)
        except StreamAlreadyRunningError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @application.get(
        "/streams/{task_id}/status",
        response_model=StreamStatusResponse,
    )
    async def stream_status(task_id: str) -> StreamStatusResponse:
        try:
            return stream_manager.get_status(task_id)
        except StreamNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @application.post(
        "/streams/{task_id}/stop",
        response_model=TaskStatsResponse,
    )
    async def stop_stream(task_id: str) -> TaskStatsResponse:
        try:
            return stream_manager.stop_stream(task_id)
        except StreamNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("live.app:app", host="0.0.0.0", port=8080, reload=False)
