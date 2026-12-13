"""End-to-end tests for Celery config (NF-15), ephemeral disk security (NF-11), manual tracking, and licenses."""

from __future__ import annotations

import base64
import io
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
import sqlalchemy as sa

from shared.crypto import encrypt_stream_to_file, generate_dek, generate_nonce
from shared.storage import ensure_storage_dirs, original_file_path, output_file_path
from video_worker.celery_app import celery_app
from video_worker.db import (
    encrypted_originals_table,
    load_enabled_tracks,
    load_single_track,
    metadata,
    tasks_table,
    tracks_table,
)
from video_worker.detectors.faces import FaceDetection
from video_worker.tasks import run_process_file, run_render_final, run_track_manual_mask


def _make_synthetic_video_bytes(tmp_path: Path, frames: int = 12, fps: float = 25.0) -> bytes:
    raw_path = tmp_path / "_source.mp4"
    writer = cv2.VideoWriter(
        str(raw_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        # Moving textured target square (for manual mask tracking)
        tx, ty = 40 + i * 6, 80 + i * 2
        cv2.rectangle(frame, (tx, ty), (tx + 50, ty + 50), (220, 200, 180), -1)
        cv2.circle(frame, (tx + 18, ty + 20), 6, (20, 20, 20), -1)
        cv2.circle(frame, (tx + 34, ty + 20), 6, (20, 20, 20), -1)
        cv2.line(frame, (tx + 15, ty + 38), (tx + 36, ty + 38), (30, 30, 180), 3)
        writer.write(frame)
    writer.release()
    data = raw_path.read_bytes()
    raw_path.unlink()
    return data


def _setup_sqlite_task(
    tmp_path: Path,
    video_bytes: bytes,
    scope_face: bool = True,
    scope_txt: bool = False,
) -> tuple[sa.Engine, Path, str, str]:
    storage_root = tmp_path / "storage"
    ensure_storage_dirs(storage_root)

    engine = sa.create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    metadata.create_all(engine)

    task_id = str(uuid.uuid4())
    tid = uuid.UUID(task_id)
    dek = generate_dek()
    nonce = generate_nonce()
    enc_path = original_file_path(task_id, root=storage_root)
    encrypt_stream_to_file(io.BytesIO(video_bytes), enc_path, dek, nonce, task_id)

    with engine.begin() as conn:
        conn.execute(
            sa.insert(tasks_table).values(
                id=tid,
                media_format="mp4",
                video_codec="h264",
                width=320,
                height=240,
                fps=25.0,
                scope_face=scope_face,
                scope_txt=scope_txt,
                scope_voice=False,
                reporter_id=None,
                status="queued",
                progress_pct=0,
                error_message=None,
            )
        )
        conn.execute(
            sa.insert(encrypted_originals_table).values(
                task_id=tid,
                path=str(enc_path),
                nonce=nonce,
            )
        )

    dek_b64 = base64.b64encode(dek).decode("ascii")
    return engine, storage_root, task_id, dek_b64


class _SingleFaceStub:
    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        return [FaceDetection(100, 70, 60, 60, 0.92)]


class _FailingFaceStub:
    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        raise RuntimeError("Symulowany błąd detektora")


def test_celery_app_contract_and_isolation() -> None:
    assert celery_app.conf.task_default_queue == "video"
    assert celery_app.conf.worker_max_tasks_per_child == 1  # NF-15
    for name in (
        "video.process_file",
        "video.track_manual_mask",
        "video.render_final",
        "video.extract_face_embeddings",
    ):
        assert name in celery_app.tasks


def test_process_file_manual_track_and_render_final_with_zero_plaintext_left(tmp_path: Path) -> None:
    video_bytes = _make_synthetic_video_bytes(tmp_path, frames=10, fps=25.0)
    engine, storage_root, task_id, dek_b64 = _setup_sqlite_task(
        tmp_path, video_bytes, scope_face=True, scope_txt=False
    )

    # 1. process_file
    res = run_process_file(
        task_id,
        dek_b64,
        engine=engine,
        storage_root=storage_root,
        face_detector=_SingleFaceStub(),
    )
    assert res["task_id"] == task_id
    assert res["faces"] == 1
    assert res["frames"] == 10
    assert Path(res["video_path"]).is_file()
    # NF-11: ephemeral input directory MUST be completely gone!
    assert not (storage_root / "work" / f"{task_id}_video_input").exists()

    # Auto track persisted in DB
    enabled = load_enabled_tracks(engine, task_id)
    assert len(enabled) == 1
    assert enabled[0]["pseudonym"] == "Osoba 1"
    assert len(enabled[0]["boxes"]) == 10

    # 2. track_manual_mask: insert manual seed box on frame 0 and propagate forward
    manual_id = uuid.uuid4()
    with engine.begin() as conn:
        conn.execute(
            sa.insert(tracks_table).values(
                id=manual_id,
                task_id=uuid.UUID(task_id),
                category="text",
                pseudonym="Tekst 1",
                is_reporter=False,
                boxes=[[0, 40, 80, 50, 50]],
                source="manual",
                enabled=True,
            )
        )

    m_res = run_track_manual_mask(
        task_id,
        str(manual_id),
        dek_b64,
        engine=engine,
        storage_root=storage_root,
    )
    assert m_res["frames"] >= 8
    assert not (storage_root / "work" / f"{task_id}_manual_{manual_id}").exists()

    updated = load_single_track(engine, task_id, str(manual_id))
    assert len(updated["boxes"]) == m_res["frames"]
    # Target moved rightward (+6 px/frame), verify tracked x progressed rightward
    assert updated["boxes"][-1][1] > updated["boxes"][0][1]

    # 3. render_final writes outputs/{task_id}.mp4 and leaves zero temp files
    r_res = run_render_final(
        task_id,
        dek_b64,
        audio_path=None,
        engine=engine,
        storage_root=storage_root,
    )
    expected_out = output_file_path(task_id, "mp4", root=storage_root)
    assert Path(r_res["output_path"]) == expected_out
    assert expected_out.is_file() and expected_out.stat().st_size > 0
    assert not (storage_root / "work" / f"{task_id}_render").exists()


def test_ephemeral_plaintext_cleaned_up_on_exception(tmp_path: Path) -> None:
    """NF-11: even when processing crashes, decrypted original MUST be shredded & deleted."""
    video_bytes = _make_synthetic_video_bytes(tmp_path, frames=4, fps=25.0)
    engine, storage_root, task_id, dek_b64 = _setup_sqlite_task(tmp_path, video_bytes)

    with pytest.raises(RuntimeError, match="Symulowany błąd detektora"):
        run_process_file(
            task_id,
            dek_b64,
            engine=engine,
            storage_root=storage_root,
            face_detector=_FailingFaceStub(),
        )

    assert not (storage_root / "work" / f"{task_id}_video_input").exists()
    # No stray input.mp4 anywhere under storage_root/work
    assert list((storage_root / "work").rglob("input.*")) == []


def test_commercial_licenses_no_banned_agpl_or_noncommercial_deps() -> None:
    root = Path(__file__).resolve().parent.parent
    for fname in ("requirements.txt", "pyproject.toml"):
        raw = (root / fname).read_text(encoding="utf-8")
        # Ignore comments when checking actual dependency declarations
        active_lines = [ln.strip().lower() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        joined = "\n".join(active_lines)
        assert "ultralytics" not in joined, f"Banned AGPL package ultralytics found in {fname}"
        assert "insightface" not in joined, f"Non-commercial insightface found in {fname}"
