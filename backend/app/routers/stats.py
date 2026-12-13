"""Single-task and global statistics endpoints + UTF-8 BOM CSV export (WF-30, WF-31)."""

from __future__ import annotations

import csv
import io
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import require_roles
from app.models import Task, TaskStats, User
from app.schemas import GlobalStatsResponse, TaskStatsResponse
from shared.enums import TaskType, UserRole

router = APIRouter(prefix="/stats", tags=["stats"])


def _query_global_rows(
    db: Session,
    from_ts: int | None,
    to_ts: int | None,
) -> list[tuple[Task, TaskStats | None]]:
    filters = []
    if from_ts is not None:
        filters.append(Task.created_at >= from_ts)
    if to_ts is not None:
        filters.append(Task.created_at <= to_ts)

    stmt = (
        select(Task, TaskStats)
        .outerjoin(TaskStats, TaskStats.task_id == Task.id)
        .where(*filters)
        .order_by(Task.created_at.desc())
    )
    return list(db.execute(stmt).all())


def _aggregate_global(
    rows: list[tuple[Task, TaskStats | None]],
    from_ts: int | None,
    to_ts: int | None,
) -> GlobalStatsResponse:
    tasks_count = len(rows)
    file_tasks = sum(1 for t, _ in rows if t.type == TaskType.FILE)
    live_tasks = sum(1 for t, _ in rows if t.type == TaskType.LIVE)

    total_duration_s = 0
    total_bytes_in = 0
    total_words_removed = 0
    total_faces = 0
    total_plates = 0
    total_texts = 0
    total_frames = 0
    total_processing_s = 0.0
    fps_values: list[float] = []
    rtf_values: list[float] = []

    for _task, st in rows:
        if st is None:
            continue
        total_duration_s += int(st.duration_s or 0)
        total_bytes_in += int(st.bytes_in or 0)
        total_words_removed += int(st.words_removed or 0)
        total_faces += int(st.faces or 0)
        total_plates += int(st.plates or 0)
        total_texts += int(st.texts or 0)
        total_frames += int(st.frames or 0)
        total_processing_s += float(st.duration_s or 0) * float(st.rtf or 0.0)
        if st.fps and st.fps > 0:
            fps_values.append(float(st.fps))
        if st.rtf and st.rtf > 0:
            rtf_values.append(float(st.rtf))

    avg_fps = round(sum(fps_values) / len(fps_values), 2) if fps_values else 0.0
    avg_rtf = round(sum(rtf_values) / len(rtf_values), 4) if rtf_values else 0.0

    return GlobalStatsResponse(
        from_ts=from_ts,
        to_ts=to_ts,
        tasks_count=tasks_count,
        file_tasks=file_tasks,
        live_tasks=live_tasks,
        total_duration_s=total_duration_s,
        total_bytes_in=total_bytes_in,
        total_words_removed=total_words_removed,
        total_faces=total_faces,
        total_plates=total_plates,
        total_texts=total_texts,
        total_frames=total_frames,
        avg_fps=avg_fps,
        avg_rtf=avg_rtf,
        total_processing_s=round(total_processing_s, 2),
    )


@router.get("/tasks/{task_id}", response_model=TaskStatsResponse)
def get_task_stats(
    task_id: uuid.UUID,
    user: User = Depends(require_roles(UserRole.EDITOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> TaskStatsResponse:
    task = db.get(Task, task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Nie znaleziono zadania.",
        )
    if user.role == UserRole.EDITOR and task.owner_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Brak dostępu do statystyk zadania innego użytkownika.",
        )

    st = db.get(TaskStats, task_id)
    if st is None:
        return TaskStatsResponse(
            task_id=str(task_id),
            faces=0,
            plates=0,
            texts=0,
            words_removed=0,
            frames=0,
            fps=0.0,
            rtf=0.0,
            bytes_in=0,
            duration_s=0,
            processing_s=0.0,
        )

    processing_s = round(float(st.duration_s or 0) * float(st.rtf or 0.0), 2)
    return TaskStatsResponse(
        task_id=str(st.task_id),
        faces=st.faces,
        plates=st.plates,
        texts=st.texts,
        words_removed=st.words_removed,
        frames=st.frames,
        fps=st.fps,
        rtf=st.rtf,
        bytes_in=st.bytes_in,
        duration_s=st.duration_s,
        processing_s=processing_s,
    )


@router.get("/global", response_model=GlobalStatsResponse)
def get_global_stats(
    from_ts: int | None = Query(default=None),
    to_ts: int | None = Query(default=None),
    _user: User = Depends(require_roles(UserRole.EDITOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> GlobalStatsResponse:
    rows = _query_global_rows(db, from_ts=from_ts, to_ts=to_ts)
    return _aggregate_global(rows, from_ts=from_ts, to_ts=to_ts)


@router.get("/global/export.csv")
def export_global_stats_csv(
    from_ts: int | None = Query(default=None),
    to_ts: int | None = Query(default=None),
    _user: User = Depends(require_roles(UserRole.EDITOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> Response:
    rows = _query_global_rows(db, from_ts=from_ts, to_ts=to_ts)
    summary = _aggregate_global(rows, from_ts=from_ts, to_ts=to_ts)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "ID zadania",
            "Typ",
            "Format",
            "Status",
            "Data utworzenia (epoch)",
            "Twarze",
            "Tablice",
            "Obszary tekstu",
            "Usunięte słowa",
            "Klatki",
            "FPS",
            "RTF",
            "Rozmiar (B)",
            "Czas trwania (s)",
            "Czas przetwarzania (s)",
        ]
    )
    for task, st in rows:
        proc_s = round(float(st.duration_s) * float(st.rtf), 2) if st else 0.0
        writer.writerow(
            [
                str(task.id),
                task.type.value,
                task.media_format or "",
                task.status.value,
                task.created_at,
                st.faces if st else 0,
                st.plates if st else 0,
                st.texts if st else 0,
                st.words_removed if st else 0,
                st.frames if st else 0,
                st.fps if st else 0.0,
                st.rtf if st else 0.0,
                st.bytes_in if st else 0,
                st.duration_s if st else 0,
                proc_s,
            ]
        )

    writer.writerow(
        [
            "PODSUMOWANIE",
            f"pliki:{summary.file_tasks};live:{summary.live_tasks}",
            f"zadania:{summary.tasks_count}",
            "",
            "",
            summary.total_faces,
            summary.total_plates,
            summary.total_texts,
            summary.total_words_removed,
            summary.total_frames,
            summary.avg_fps,
            summary.avg_rtf,
            summary.total_bytes_in,
            summary.total_duration_s,
            summary.total_processing_s,
        ]
    )

    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="statystyki_globalne.csv"',
            "Cache-Control": "no-store",
        },
    )
