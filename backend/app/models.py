"""SQLAlchemy 2.0 ORM models matching docs/contracts/schema.sql (all 10 tables)."""

from __future__ import annotations

import time
import uuid
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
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


def _now_ts() -> int:
    return int(time.time())


def _pg_enum(enum_cls: type, name: str) -> SAEnum:
    return SAEnum(
        enum_cls,
        name=name,
        values_callable=lambda cls: [member.value for member in cls],
        native_enum=True,
    )


JSONType = JSON().with_variant(JSONB(), "postgresql")


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    login: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    totp_secret: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    role: Mapped[UserRole] = mapped_column(_pg_enum(UserRole, "user_role"), nullable=False)
    failed_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_until: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    created_at: Mapped[int] = mapped_column(BigInteger, nullable=False, default=_now_ts)

    sessions: Mapped[list["UserSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    tasks: Mapped[list["Task"]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )


class UserSession(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        Index("idx_sessions_user_id", "user_id"),
        Index("idx_sessions_expires_at", "expires_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    ip: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[int] = mapped_column(BigInteger, nullable=False)
    last_activity_at: Mapped[int] = mapped_column(BigInteger, nullable=False)
    expires_at: Mapped[int] = mapped_column(BigInteger, nullable=False)

    user: Mapped["User"] = relationship(back_populates="sessions")


class SystemSetting(Base):
    __tablename__ = "system_settings"
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_system_settings_singleton"),
        CheckConstraint(
            "default_retention_s BETWEEN 5 AND 604800",
            name="ck_system_settings_retention_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    default_retention_s: Mapped[int] = mapped_column(Integer, nullable=False, default=86400)
    updated_at: Mapped[int] = mapped_column(BigInteger, nullable=False, default=_now_ts)
    updated_by: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )


class ReporterProfile(Base):
    __tablename__ = "reporter_profiles"
    __table_args__ = (
        CheckConstraint("photo_count BETWEEN 3 AND 10", name="ck_reporter_photo_count"),
        CheckConstraint("voice_duration_s >= 30.0", name="ck_reporter_voice_duration"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    face_embeddings_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    voice_embedding_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    photo_count: Mapped[int] = mapped_column(Integer, nullable=False)
    voice_duration_s: Mapped[float] = mapped_column(Float, nullable=False)
    consent_at: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_by: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[int] = mapped_column(BigInteger, nullable=False, default=_now_ts)


class Task(Base):
    __tablename__ = "tasks"
    __table_args__ = (
        CheckConstraint("progress_pct BETWEEN 0 AND 100", name="ck_tasks_progress_pct"),
        CheckConstraint("retention_s BETWEEN 5 AND 604800", name="ck_tasks_retention_s"),
        CheckConstraint("scope_face OR scope_txt OR scope_voice", name="ck_tasks_any_scope"),
        Index("idx_tasks_owner_id", "owner_id"),
        Index("idx_tasks_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    type: Mapped[TaskType] = mapped_column(_pg_enum(TaskType, "task_type"), nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(512), nullable=True)
    media_format: Mapped[str | None] = mapped_column(String(16), nullable=True)
    video_codec: Mapped[str | None] = mapped_column(String(32), nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    scope_face: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    scope_txt: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    scope_voice: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    reporter_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("reporter_profiles.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[TaskStatus] = mapped_column(
        _pg_enum(TaskStatus, "task_status"), nullable=False, default=TaskStatus.QUEUED
    )
    progress_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    rtsp_source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    rtsp_output_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    retention_s: Mapped[int] = mapped_column(Integer, nullable=False)
    processing_wrapped_key: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    original_deleted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[int] = mapped_column(BigInteger, nullable=False, default=_now_ts)
    finished_at: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    owner: Mapped["User"] = relationship(back_populates="tasks")
    encrypted_original: Mapped["EncryptedOriginal | None"] = relationship(
        back_populates="task", uselist=False, cascade="all, delete-orphan"
    )
    tracks: Mapped[list["Track"]] = relationship(
        back_populates="task", cascade="all, delete-orphan"
    )
    speech_segments: Mapped[list["SpeechSegment"]] = relationship(
        back_populates="task", cascade="all, delete-orphan"
    )
    stats: Mapped["TaskStats | None"] = relationship(
        back_populates="task", uselist=False, cascade="all, delete-orphan"
    )


class EncryptedOriginal(Base):
    __tablename__ = "encrypted_originals"
    __table_args__ = (
        Index("idx_encrypted_originals_delete_at", "delete_at"),
    )

    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), primary_key=True
    )
    path: Mapped[str] = mapped_column(Text, nullable=False)
    nonce: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    wrapped_key: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    kdf_salt: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    delete_at: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    task: Mapped["Task"] = relationship(back_populates="encrypted_original")


class Track(Base):
    __tablename__ = "tracks"
    __table_args__ = (
        Index("idx_tracks_task_id", "task_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False
    )
    category: Mapped[TrackCategory] = mapped_column(
        _pg_enum(TrackCategory, "track_category"), nullable=False
    )
    pseudonym: Mapped[str] = mapped_column(String(64), nullable=False)
    is_reporter: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    boxes: Mapped[list[Any]] = mapped_column(JSONType, nullable=False, default=list)
    source: Mapped[TrackSource] = mapped_column(
        _pg_enum(TrackSource, "track_source"), nullable=False, default=TrackSource.AUTO
    )
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    task: Mapped["Task"] = relationship(back_populates="tracks")


class SpeechSegment(Base):
    __tablename__ = "speech_segments"
    __table_args__ = (
        CheckConstraint("start_ms >= 0", name="ck_speech_start_ms"),
        CheckConstraint("end_ms >= start_ms", name="ck_speech_end_ms"),
        Index("idx_speech_segments_task_id", "task_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False
    )
    speaker: Mapped[str] = mapped_column(String(64), nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    text_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    pii_type: Mapped[PiiType | None] = mapped_column(
        _pg_enum(PiiType, "pii_type"), nullable=True
    )
    action: Mapped[SpeechAction] = mapped_column(
        _pg_enum(SpeechAction, "speech_action"), nullable=False, default=SpeechAction.KEEP
    )
    source: Mapped[TrackSource] = mapped_column(
        _pg_enum(TrackSource, "track_source"), nullable=False, default=TrackSource.AUTO
    )
    is_reporter: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    task: Mapped["Task"] = relationship(back_populates="speech_segments")


class AuditEvent(Base):
    __tablename__ = "audit_events"
    __table_args__ = (
        Index("idx_audit_events_timestamp", "timestamp"),
        Index("idx_audit_events_task_id", "task_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # Note: intentionally no ON DELETE SET NULL FK cascade so immutable audit triggers
    # never block user/task deletion and historical IDs remain permanently intact (WF-27).
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    action: Mapped[AuditAction] = mapped_column(
        _pg_enum(AuditAction, "audit_action"), nullable=False
    )
    task_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    timestamp: Mapped[int] = mapped_column(BigInteger, nullable=False, default=_now_ts)
    ip: Mapped[str] = mapped_column(String(64), nullable=False)
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)


class TaskStats(Base):
    __tablename__ = "task_stats"

    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("tasks.id", ondelete="CASCADE"), primary_key=True
    )
    faces: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    plates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    texts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    words_removed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    rtf: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    bytes_in: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    duration_s: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    task: Mapped["Task"] = relationship(back_populates="stats")
