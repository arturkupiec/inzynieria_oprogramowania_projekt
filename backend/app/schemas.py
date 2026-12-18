"""Pydantic v2 request and response schemas aligned with docs/contracts/openapi.yaml."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from shared.enums import (
    AuditAction,
    PiiType,
    SpeechAction,
    TaskStatus,
    TaskType,
    TrackCategory,
    TrackSource,
    UserRole,
)


# --- Auth ---
class LoginRequest(BaseModel):
    login: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1)
    totp_code: str | None = None


class AuthMeResponse(BaseModel):
    id: str
    login: str
    role: UserRole


# --- Users ---
class UserCreateRequest(BaseModel):
    login: str = Field(min_length=2, max_length=128)
    password: str = Field(min_length=8, max_length=256)
    role: UserRole

    @field_validator("login")
    @classmethod
    def _strip_login(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Login musi zawierać co najmniej 2 znaki.")
        return cleaned


class UserUpdateRequest(BaseModel):
    role: UserRole | None = None
    unlock: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=256)


class UserResponse(BaseModel):
    id: str
    login: str
    role: UserRole
    failed_attempts: int
    locked_until: int | None
    created_at: int


class UserCreatedResponse(UserResponse):
    totp_secret: str
    otpauth_uri: str


# --- Settings ---
class RetentionSettingsResponse(BaseModel):
    default_retention_s: int
    updated_at: int | None = None


class RetentionSettingsUpdateRequest(BaseModel):
    default_retention_s: int = Field(ge=5, le=604800)


# --- Reporters ---
class ReporterResponse(BaseModel):
    id: str
    name: str
    photo_count: int
    voice_duration_s: float
    consent_at: int
    created_at: int


# --- Tasks ---
class TaskResponse(BaseModel):
    id: str
    type: TaskType
    original_filename: str | None = None
    media_format: str | None = None
    video_codec: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    scope_face: bool
    scope_txt: bool
    scope_voice: bool
    reporter_id: str | None = None
    status: TaskStatus
    progress_pct: int
    error_message: str | None = None
    retention_s: int
    original_deleted: bool
    created_at: int
    finished_at: int | None = None
    delete_at: int | None = None
    rtsp_source_url: str | None = None
    rtsp_output_url: str | None = None
    has_result: bool = False


class TrackResponse(BaseModel):
    id: str
    category: TrackCategory
    pseudonym: str
    is_reporter: bool
    boxes: list[list[int | float]]
    source: TrackSource
    enabled: bool


class SpeechSegmentResponse(BaseModel):
    id: str
    speaker: str
    start_ms: int
    end_ms: int
    text: str
    pii_type: PiiType | None = None
    action: SpeechAction
    source: TrackSource
    is_reporter: bool


class ReviewResponse(BaseModel):
    task: TaskResponse
    tracks: list[TrackResponse]
    speech_segments: list[SpeechSegmentResponse]
    preview_url: str
    preview_version: int = 0


class ManualTrackInput(BaseModel):
    category: TrackCategory
    frame: int = Field(ge=0)
    x: int
    y: int
    w: int = Field(ge=1)
    h: int = Field(ge=1)


class SpeechUpdateInput(BaseModel):
    segment_id: uuid.UUID
    action: SpeechAction


class ManualSpeechBeepInput(BaseModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=1)


class CorrectionsRequest(BaseModel):
    disabled_track_ids: list[uuid.UUID] = Field(default_factory=list)
    enabled_track_ids: list[uuid.UUID] = Field(default_factory=list)
    manual_tracks: list[ManualTrackInput] = Field(default_factory=list)
    speech_updates: list[SpeechUpdateInput] = Field(default_factory=list)
    manual_speech_beeps: list[ManualSpeechBeepInput] = Field(default_factory=list)


# --- Live ---
class LiveStartRequest(BaseModel):
    source_url: str = Field(min_length=7)
    scope_face: bool = True
    scope_txt: bool = True
    scope_voice: bool = True
    reporter_id: uuid.UUID | None = None
    retention_s: int | None = Field(default=None, ge=5, le=604800)


class LiveStartResponse(BaseModel):
    task_id: str
    output_rtsp_url: str
    status: TaskStatus


class LiveStatusResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str
    running: bool
    failsafe_active: bool = False
    failsafe_reason: str | None = None
    latency_ms: float = 0.0
    fps: float = 0.0
    buffer_fill_s: float = 0.0


# --- Restore ---
class RestoreTaskSummary(BaseModel):
    task_id: str
    original_filename: str | None
    media_format: str | None
    owner_login: str | None
    created_at: int
    finished_at: int | None
    delete_at: int | None


class RestoreRequest(BaseModel):
    key_password: str = Field(min_length=1)
    totp_code: str | None = None


# --- Audit ---
class AuditEventResponse(BaseModel):
    id: str
    user_id: str | None
    user_login: str | None = None
    action: AuditAction
    task_id: str | None
    timestamp: int
    ip: str
    details: dict[str, Any] | None = None


class AuditListResponse(BaseModel):
    items: list[AuditEventResponse]
    total: int
    limit: int
    offset: int


# --- Stats ---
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
    processing_s: float


class GlobalStatsResponse(BaseModel):
    from_ts: int | None
    to_ts: int | None
    tasks_count: int
    file_tasks: int
    live_tasks: int
    total_duration_s: int
    total_bytes_in: int
    total_words_removed: int
    total_faces: int
    total_plates: int
    total_texts: int
    total_frames: int
    avg_fps: float
    avg_rtf: float
    total_processing_s: float
