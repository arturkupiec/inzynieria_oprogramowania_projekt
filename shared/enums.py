"""Domain enums matching docs/contracts/schema.sql and PDF Section 7.4."""

from enum import StrEnum


class UserRole(StrEnum):
    EDITOR = "editor"
    RESTORER = "restorer"
    ADMIN = "admin"


class TaskType(StrEnum):
    FILE = "file"
    LIVE = "live"


class TaskStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    REVIEW = "review"
    RENDERING = "rendering"
    APPROVED = "approved"
    FAILED = "failed"


class TrackCategory(StrEnum):
    FACE = "face"
    PLATE = "plate"
    TEXT = "text"


class TrackSource(StrEnum):
    AUTO = "auto"
    MANUAL = "manual"


class PiiType(StrEnum):
    PERSON_NAME = "person_name"
    PESEL = "pesel"
    ADDRESS = "address"
    PHONE = "phone"
    EMAIL = "email"
    DOCUMENT_NUMBER = "document_number"
    BANK_ACCOUNT = "bank_account"
    LICENSE_PLATE = "license_plate"
    BIRTH_DATE = "birth_date"


class SpeechAction(StrEnum):
    KEEP = "keep"
    BEEP = "beep"


class AuditAction(StrEnum):
    LOGIN_SUCCESS = "login_success"
    LOGIN_FAILED = "login_failed"
    ACCOUNT_LOCKED = "account_locked"
    LOGOUT = "logout"
    USER_CREATED = "user_created"
    USER_UPDATED = "user_updated"
    USER_DELETED = "user_deleted"
    REPORTER_CREATED = "reporter_created"
    REPORTER_DELETED = "reporter_deleted"
    TASK_CREATED = "task_created"
    TASK_CORRECTIONS_SAVED = "task_corrections_saved"
    TASK_APPROVED = "task_approved"
    TASK_DELETED = "task_deleted"
    LIVE_STARTED = "live_started"
    LIVE_STOPPED = "live_stopped"
    LIVE_FAILSAFE_TRIGGERED = "live_failsafe_triggered"
    ORIGINAL_RESTORED = "original_restored"
    ORIGINAL_RESTORE_DENIED = "original_restore_denied"
    RETENTION_CONFIG_CHANGED = "retention_config_changed"
    RETENTION_PURGED = "retention_purged"
