"""PostgreSQL persistence layer for the video worker (conforms to docs/contracts/schema.sql)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from shared.config import get_settings
from shared.crypto import decrypt_field

metadata = sa.MetaData()

_JSONB = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_TRACK_CATEGORY = sa.Enum("face", "plate", "text", name="track_category", create_type=False)
_TRACK_SOURCE = sa.Enum("auto", "manual", name="track_source", create_type=False)
_TASK_STATUS = sa.Enum(
    "queued", "processing", "review", "rendering", "approved", "failed",
    name="task_status",
    create_type=False,
)

tasks_table = sa.Table(
    "tasks",
    metadata,
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("media_format", sa.String(16)),
    sa.Column("video_codec", sa.String(32)),
    sa.Column("width", sa.Integer()),
    sa.Column("height", sa.Integer()),
    sa.Column("fps", sa.Float()),
    sa.Column("scope_face", sa.Boolean(), nullable=False),
    sa.Column("scope_txt", sa.Boolean(), nullable=False),
    sa.Column("scope_voice", sa.Boolean(), nullable=False),
    sa.Column("reporter_id", sa.Uuid(), nullable=True),
    sa.Column("status", _TASK_STATUS, nullable=False),
    sa.Column("progress_pct", sa.Integer(), nullable=False),
    sa.Column("error_message", sa.Text(), nullable=True),
)

encrypted_originals_table = sa.Table(
    "encrypted_originals",
    metadata,
    sa.Column("task_id", sa.Uuid(), primary_key=True),
    sa.Column("path", sa.Text(), nullable=False),
    sa.Column("nonce", sa.LargeBinary(), nullable=False),
)

reporter_profiles_table = sa.Table(
    "reporter_profiles",
    metadata,
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("name", sa.String(255), nullable=False),
    sa.Column("face_embeddings_encrypted", sa.LargeBinary(), nullable=False),
)

tracks_table = sa.Table(
    "tracks",
    metadata,
    sa.Column("id", sa.Uuid(), primary_key=True, default=uuid.uuid4),
    sa.Column("task_id", sa.Uuid(), nullable=False),
    sa.Column("category", _TRACK_CATEGORY, nullable=False),
    sa.Column("pseudonym", sa.String(64), nullable=False),
    sa.Column("is_reporter", sa.Boolean(), nullable=False, default=False),
    sa.Column("boxes", _JSONB, nullable=False),
    sa.Column("source", _TRACK_SOURCE, nullable=False, default="auto"),
    sa.Column("enabled", sa.Boolean(), nullable=False, default=True),
)


@dataclass(frozen=True)
class TaskContext:
    task_id: str
    media_format: str
    video_codec: str
    width: int | None
    height: int | None
    fps: float | None
    scope_face: bool
    scope_txt: bool
    original_path: str
    original_nonce: bytes
    reporter_embeddings: list[list[float]]


def _as_uuid(value: str | uuid.UUID) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def create_db_engine(database_url: str | None = None) -> sa.Engine:
    url = database_url or get_settings().database_url
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if not url.startswith("sqlite"):
        kwargs["pool_size"] = 2
        kwargs["max_overflow"] = 2
    return sa.create_engine(url, **kwargs)


def load_task_context(engine: sa.Engine, task_id: str) -> TaskContext:
    tid = _as_uuid(task_id)
    with engine.connect() as conn:
        t_row = conn.execute(
            sa.select(tasks_table).where(tasks_table.c.id == tid)
        ).mappings().first()
        if t_row is None:
            raise ValueError(f"Nie znaleziono zadania o identyfikatorze {task_id}.")

        orig_row = conn.execute(
            sa.select(encrypted_originals_table).where(encrypted_originals_table.c.task_id == tid)
        ).mappings().first()
        if orig_row is None:
            raise ValueError(f"Brak zaszyfrowanego oryginału dla zadania {task_id}.")

        reporter_embeddings: list[list[float]] = []
        if t_row["reporter_id"] is not None:
            rep_row = conn.execute(
                sa.select(reporter_profiles_table).where(
                    reporter_profiles_table.c.id == t_row["reporter_id"]
                )
            ).mappings().first()
            if rep_row is not None and rep_row["face_embeddings_encrypted"]:
                master_key = get_settings().server_master_key
                raw = decrypt_field(bytes(rep_row["face_embeddings_encrypted"]), master_key)
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, list):
                    reporter_embeddings = [
                        [float(x) for x in vec] for vec in parsed if isinstance(vec, list)
                    ]

        return TaskContext(
            task_id=str(tid),
            media_format=str(t_row["media_format"] or "mp4").lower().lstrip("."),
            video_codec=str(t_row["video_codec"] or "h264").lower(),
            width=t_row["width"],
            height=t_row["height"],
            fps=t_row["fps"],
            scope_face=bool(t_row["scope_face"]),
            scope_txt=bool(t_row["scope_txt"]),
            original_path=str(orig_row["path"]),
            original_nonce=bytes(orig_row["nonce"]),
            reporter_embeddings=reporter_embeddings,
        )


def save_auto_tracks(engine: sa.Engine, task_id: str, tracks: Sequence[dict[str, Any]]) -> None:
    """Replace auto-generated tracks for ``task_id`` while preserving any manual tracks."""
    tid = _as_uuid(task_id)
    with engine.begin() as conn:
        conn.execute(
            sa.delete(tracks_table).where(
                sa.and_(tracks_table.c.task_id == tid, tracks_table.c.source == "auto")
            )
        )
        if tracks:
            rows = [
                {
                    "id": uuid.uuid4(),
                    "task_id": tid,
                    "category": str(tr["category"]),
                    "pseudonym": str(tr["pseudonym"]),
                    "is_reporter": bool(tr.get("is_reporter", False)),
                    "boxes": list(tr.get("boxes") or []),
                    "source": "auto",
                    "enabled": bool(tr.get("enabled", True)),
                }
                for tr in tracks
            ]
            conn.execute(sa.insert(tracks_table), rows)


def load_enabled_tracks(engine: sa.Engine, task_id: str) -> list[dict[str, Any]]:
    tid = _as_uuid(task_id)
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(tracks_table).where(
                sa.and_(tracks_table.c.task_id == tid, tracks_table.c.enabled.is_(True))
            )
        ).mappings().all()
        return [
            {
                "id": str(r["id"]),
                "category": str(r["category"]),
                "pseudonym": str(r["pseudonym"]),
                "is_reporter": bool(r["is_reporter"]),
                "boxes": list(r["boxes"] or []),
                "source": str(r["source"]),
                "enabled": bool(r["enabled"]),
            }
            for r in rows
        ]


def load_single_track(engine: sa.Engine, task_id: str, track_id: str) -> dict[str, Any]:
    tid = _as_uuid(task_id)
    trid = _as_uuid(track_id)
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(tracks_table).where(
                sa.and_(tracks_table.c.task_id == tid, tracks_table.c.id == trid)
            )
        ).mappings().first()
        if row is None:
            raise ValueError(f"Nie znaleziono ścieżki maski {track_id} w zadaniu {task_id}.")
        return {
            "id": str(row["id"]),
            "category": str(row["category"]),
            "pseudonym": str(row["pseudonym"]),
            "is_reporter": bool(row["is_reporter"]),
            "boxes": list(row["boxes"] or []),
            "source": str(row["source"]),
            "enabled": bool(row["enabled"]),
        }


def update_track_boxes(engine: sa.Engine, track_id: str, boxes: list[list[int]]) -> None:
    trid = _as_uuid(track_id)
    with engine.begin() as conn:
        conn.execute(
            sa.update(tracks_table).where(tracks_table.c.id == trid).values(boxes=boxes)
        )


def update_task_progress(
    engine: sa.Engine,
    task_id: str,
    progress_pct: int | None = None,
    status: str | None = None,
    error_message: str | None = None,
) -> None:
    tid = _as_uuid(task_id)
    vals: dict[str, Any] = {}
    if progress_pct is not None:
        clamped = max(0, min(100, int(progress_pct)))
        vals["progress_pct"] = sa.case(
            (tasks_table.c.progress_pct < clamped, clamped),
            else_=tasks_table.c.progress_pct,
        )
    if status is not None:
        vals["status"] = status
    if error_message is not None:
        vals["error_message"] = error_message
    if not vals:
        return
    with engine.begin() as conn:
        conn.execute(sa.update(tasks_table).where(tasks_table.c.id == tid).values(**vals))
