"""Pydantic schemas for ReportersWatch Live RTSP control plane API."""

from __future__ import annotations

from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator


ALLOWED_SOURCE_SCHEMES = {"rtsp", "rtsps", "synthetic", "memory"}
ALLOWED_OUTPUT_SCHEMES = {"rtsp", "rtsps", "null", "memory"}


class HealthResponse(BaseModel):
    status: str = "ok"
    device: str


class StartStreamRequest(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=128)
    source_url: str = Field(..., min_length=1, max_length=2048)
    output_rtsp_url: str | None = Field(default=None, max_length=2048)
    scope_face: bool = True
    scope_txt: bool = True
    scope_voice: bool = True
    reporter_face_embeddings: list[list[float]] | None = None
    reporter_voice_embedding: list[float] | None = None
    # Opcjonalne parametry strojenia (domyślnie 1080p @ 30 kl./s, bufor 10 s, limit 15 s)
    width: int = Field(default=1920, ge=160, le=1920)
    height: int = Field(default=1080, ge=90, le=1080)
    fps: float = Field(default=30.0, gt=0.0, le=30.0)
    buffer_seconds: float | None = Field(default=None, ge=0.0, le=14.5)
    max_latency_seconds: float | None = Field(default=None, gt=0.0, le=15.0)
    heartbeat_timeout_s: float = Field(default=1.5, ge=0.1, le=10.0)

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        cleaned = value.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in ALLOWED_SOURCE_SCHEMES:
            raise ValueError(
                "Nieprawidłowy adres źródła RTSP — wymagany protokół rtsp:// lub rtsps://."
            )
        if not parsed.netloc and not parsed.path:
            raise ValueError("Adres źródła RTSP musi zawierać host lub identyfikator strumienia.")
        return cleaned

    @field_validator("output_rtsp_url")
    @classmethod
    def validate_output_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in ALLOWED_OUTPUT_SCHEMES:
            raise ValueError(
                "Nieprawidłowy adres wyjściowy RTSP — wymagany protokół rtsp:// lub rtsps://."
            )
        return cleaned

    @model_validator(mode="after")
    def validate_scope_and_budget(self) -> StartStreamRequest:
        if not (self.scope_face or self.scope_txt or self.scope_voice):
            raise ValueError(
                "Wymagany jest co najmniej jeden aktywny zakres anonimizacji (FACE, TXT lub VOICE)."
            )
        if (
            self.buffer_seconds is not None
            and self.max_latency_seconds is not None
            and self.buffer_seconds > self.max_latency_seconds
        ):
            raise ValueError(
                "Czas buforowania nie może przekraczać maksymalnego dopuszczalnego opóźnienia."
            )
        return self


class StartStreamResponse(BaseModel):
    task_id: str
    output_rtsp_url: str
    status: str = "running"
    buffer_seconds: float
    max_latency_seconds: float


class StreamStatusResponse(BaseModel):
    task_id: str
    running: bool
    failsafe_active: bool
    failsafe_reason: str | None = None
    latency_ms: float
    fps: float
    buffer_fill_s: float


class TaskStatsResponse(BaseModel):
    task_id: str
    faces: int
    plates: int
    texts: int
    words_removed: int
    frames: int
    fps: float
    rtf: float
    bytes_in: int
    duration_s: int
