"""Celery tasks for the video worker (contract: docs/contracts/celery_tasks.md)."""

from __future__ import annotations

import base64
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import sqlalchemy as sa

from shared.crypto import decrypt_file_to_path
from shared.storage import (
    ensure_storage_dirs,
    ephemeral_work_dir,
    original_file_path,
    output_file_path,
    preview_file_path,
    work_dir_path,
)
from video_worker.celery_app import celery_app
from video_worker.db import (
    TaskContext,
    create_db_engine,
    load_enabled_tracks,
    load_single_track,
    load_task_context,
    save_auto_tracks,
    update_task_progress,
    update_track_boxes,
)
from video_worker.detectors.embeddings import FaceEmbedder
from video_worker.detectors.faces import FaceDetector
from video_worker.pipeline import (
    VideoAnonymizerPipeline,
    apply_tracks_to_frame,
    index_tracks_by_frame,
)
from video_worker.settings import FACE_SCORE_THRESHOLD, MASK_MARGIN_PCT_FILE
from video_worker.tracking.manual import track_manual_box_sequence
from video_worker.video_io import VideoWriterPipe, iter_video_frames, normalize_container, probe_video

logger = logging.getLogger(__name__)


def _decode_dek(dek_b64: str) -> bytes:
    try:
        dek = base64.b64decode(dek_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("Nieprawidłowy format klucza szyfrowania zadania (DEK).") from exc
    if len(dek) != 32:
        raise ValueError("Nieprawidłowa długość klucza szyfrowania zadania (wymagane 32 bajty).")
    return dek


def _resolve_original_path(ctx: TaskContext, storage_root: Path | None = None) -> Path:
    p = Path(ctx.original_path)
    if p.is_file():
        return p
    fallback = original_file_path(ctx.task_id, root=storage_root)
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Brak pliku zaszyfrowanego oryginału dla zadania {ctx.task_id}.")


# ---------------------------------------------------------------------------------------------
# Core testable task implementations
# ---------------------------------------------------------------------------------------------
def run_process_file(
    task_id: str,
    dek_b64: str,
    *,
    engine: sa.Engine | None = None,
    storage_root: Path | None = None,
    face_detector: Any | None = None,
    face_embedder: Any | None = None,
    text_plate_detector: Any | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    dek = _decode_dek(dek_b64)
    own_engine = engine is None
    eng = engine or create_db_engine()
    ensure_storage_dirs(root=storage_root)

    try:
        ctx = load_task_context(eng, task_id)
        update_task_progress(eng, task_id, progress_pct=5, status="processing")
        ext = normalize_container(ctx.media_format)
        enc_path = _resolve_original_path(ctx, storage_root=storage_root)

        out_work_dir = work_dir_path(task_id, root=storage_root)
        out_work_dir.mkdir(parents=True, exist_ok=True)
        video_anon_path = out_work_dir / f"video_anon.{ext}"

        # Plaintext original lives strictly inside an isolated ephemeral work dir that is
        # crypto-shredded unconditionally on exit (NF-11), without racing audio.process_file.
        with ephemeral_work_dir(f"{task_id}_video_input", root=storage_root) as tmp_dir:
            input_path = tmp_dir / f"input.{ext}"
            decrypt_file_to_path(enc_path, input_path, dek, ctx.original_nonce, task_id)

            meta = probe_video(input_path, fallback_codec=ctx.video_codec, fallback_container=ext)
            fps = meta.fps if meta.fps > 0 else (ctx.fps or 25.0)
            total_est = max(1, meta.frame_count)
            run_pipeline = ctx.scope_face or ctx.scope_txt

            pipeline = (
                VideoAnonymizerPipeline(
                    fps=fps,
                    scope_face=ctx.scope_face,
                    scope_txt=ctx.scope_txt,
                    reporter_embeddings=ctx.reporter_embeddings,
                    margin_pct=MASK_MARGIN_PCT_FILE,
                    face_detector=face_detector,
                    face_embedder=face_embedder,
                    text_plate_detector=text_plate_detector,
                )
                if run_pipeline
                else None
            )

            frames_count = 0
            last_pct = 5
            preview_preset = os.getenv("VIDEO_PREVIEW_PRESET") or None
            with VideoWriterPipe(
                output_path=video_anon_path,
                width=meta.width,
                height=meta.height,
                fps=fps,
                codec=meta.codec,
                container=ext,
                audio_path=None,
                preset=preview_preset,
            ) as writer:
                for fidx, frame in iter_video_frames(input_path, meta=meta):
                    if pipeline is not None:
                        res = pipeline.process_frame(frame, frame_idx=fidx)
                        writer.write(res.frame)
                    else:
                        writer.write(frame)
                    frames_count += 1
                    pct = 5 + int(85 * min(1.0, frames_count / total_est))
                    if pct >= last_pct + 2:
                        update_task_progress(eng, task_id, progress_pct=min(90, pct))
                        last_pct = pct
                    if frames_count % 50 == 0:
                        logger.info(
                            "Postęp wideo zadania %s: %d/%d klatek (%d%%)",
                            task_id,
                            frames_count,
                            total_est,
                            min(90, pct),
                        )

        tracks_data = pipeline.export_tracks() if pipeline is not None else []
        save_auto_tracks(eng, task_id, tracks_data)
        stats = pipeline.stats() if pipeline is not None else {
            "faces": 0,
            "plates": 0,
            "texts": 0,
            "frames": frames_count,
        }
        update_task_progress(eng, task_id, progress_pct=90)
        elapsed = round(time.monotonic() - t0, 3)

        return {
            "task_id": task_id,
            "video_path": str(video_anon_path),
            "faces": int(stats["faces"]),
            "plates": int(stats["plates"]),
            "texts": int(stats["texts"]),
            "frames": int(frames_count),
            "fps": float(fps),
            "processing_s": float(elapsed),
        }
    except Exception as exc:
        logger.exception("Błąd przetwarzania wideo dla zadania %s", task_id)
        try:
            update_task_progress(
                eng,
                task_id,
                status="failed",
                error_message=f"Błąd przetwarzania wideo: {exc}",
            )
        except Exception:
            pass
        raise
    finally:
        if own_engine:
            eng.dispose()


def run_track_manual_mask(
    task_id: str,
    track_id: str,
    dek_b64: str,
    *,
    engine: sa.Engine | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    dek = _decode_dek(dek_b64)
    own_engine = engine is None
    eng = engine or create_db_engine()
    ensure_storage_dirs(root=storage_root)

    try:
        ctx = load_task_context(eng, task_id)
        track = load_single_track(eng, task_id, track_id)
        boxes = track.get("boxes") or []
        if not boxes or len(boxes[0]) < 5:
            raise ValueError("Ręczna maska musi zawierać co najmniej jeden początkowy obszar [klatka, x, y, w, h].")

        start_frame = int(boxes[0][0])
        initial_box = (int(boxes[0][1]), int(boxes[0][2]), int(boxes[0][3]), int(boxes[0][4]))
        ext = normalize_container(ctx.media_format)
        enc_path = _resolve_original_path(ctx, storage_root=storage_root)

        with ephemeral_work_dir(f"{task_id}_manual_{track_id}", root=storage_root) as tmp_dir:
            input_path = tmp_dir / f"input.{ext}"
            decrypt_file_to_path(enc_path, input_path, dek, ctx.original_nonce, task_id)
            meta = probe_video(input_path, fallback_codec=ctx.video_codec, fallback_container=ext)
            fps = meta.fps if meta.fps > 0 else (ctx.fps or 25.0)
            tracked = track_manual_box_sequence(
                iter_video_frames(input_path, meta=meta),
                start_frame=start_frame,
                initial_box=initial_box,
                fps=fps,
            )

        if not tracked:
            tracked = [[start_frame, *initial_box]]
        update_track_boxes(eng, track_id, tracked)
        return {
            "task_id": task_id,
            "track_id": track_id,
            "frames": len(tracked),
        }
    finally:
        if own_engine:
            eng.dispose()


def run_render_final(
    task_id: str,
    dek_b64: str,
    audio_path: str | None = None,
    *,
    engine: sa.Engine | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    dek = _decode_dek(dek_b64)
    own_engine = engine is None
    eng = engine or create_db_engine()
    ensure_storage_dirs(root=storage_root)

    try:
        ctx = load_task_context(eng, task_id)
        enabled_tracks = load_enabled_tracks(eng, task_id)
        by_frame = index_tracks_by_frame(enabled_tracks)
        ext = normalize_container(ctx.media_format)
        enc_path = _resolve_original_path(ctx, storage_root=storage_root)
        final_output_path = output_file_path(task_id, ext, root=storage_root)
        final_output_path.parent.mkdir(parents=True, exist_ok=True)

        valid_audio = audio_path if (audio_path and Path(audio_path).is_file()) else None
        rng = np.random.default_rng()

        with ephemeral_work_dir(f"{task_id}_render", root=storage_root) as tmp_dir:
            input_path = tmp_dir / f"input.{ext}"
            temp_out = tmp_dir / f"final.{ext}"
            decrypt_file_to_path(enc_path, input_path, dek, ctx.original_nonce, task_id)
            meta = probe_video(input_path, fallback_codec=ctx.video_codec, fallback_container=ext)
            fps = meta.fps if meta.fps > 0 else (ctx.fps or 25.0)

            with VideoWriterPipe(
                output_path=temp_out,
                width=meta.width,
                height=meta.height,
                fps=fps,
                codec=meta.codec,
                container=ext,
                audio_path=valid_audio,
            ) as writer:
                for fidx, frame in iter_video_frames(input_path, meta=meta):
                    masked = apply_tracks_to_frame(frame, fidx, by_frame, rng=rng)
                    writer.write(masked)

            shutil.move(str(temp_out), str(final_output_path))

        return {
            "task_id": task_id,
            "output_path": str(final_output_path),
        }
    except Exception as exc:
        logger.exception("Błąd renderowania pliku końcowego dla zadania %s", task_id)
        try:
            update_task_progress(
                eng,
                task_id,
                status="failed",
                error_message=f"Błąd renderowania pliku końcowego: {exc}",
            )
        except Exception:
            pass
        raise
    finally:
        if own_engine:
            eng.dispose()


def run_render_preview(
    task_id: str,
    dek_b64: str,
    audio_path: str | None = None,
    *,
    engine: sa.Engine | None = None,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Re-render preview video reflecting updated enabled/disabled/manual tracks (no AI re-detection)."""
    dek = _decode_dek(dek_b64)
    own_engine = engine is None
    eng = engine or create_db_engine()
    ensure_storage_dirs(root=storage_root)

    try:
        ctx = load_task_context(eng, task_id)
        enabled_tracks = load_enabled_tracks(eng, task_id)
        by_frame = index_tracks_by_frame(enabled_tracks)
        ext = normalize_container(ctx.media_format)
        enc_path = _resolve_original_path(ctx, storage_root=storage_root)
        dest_preview = preview_file_path(task_id, ext, root=storage_root)
        dest_preview.parent.mkdir(parents=True, exist_ok=True)

        # Reuse updated audio_path if provided, else keep anonymized audio from current preview
        if audio_path and Path(audio_path).is_file():
            valid_audio: str | None = audio_path
        elif dest_preview.is_file():
            valid_audio = str(dest_preview)
        else:
            valid_audio = None

        rng = np.random.default_rng()
        preview_preset = os.getenv("VIDEO_PREVIEW_PRESET") or "veryfast"

        with ephemeral_work_dir(f"{task_id}_preview_render", root=storage_root) as tmp_dir:
            input_path = tmp_dir / f"input.{ext}"
            temp_prev = tmp_dir / f"preview.{ext}"
            decrypt_file_to_path(enc_path, input_path, dek, ctx.original_nonce, task_id)
            meta = probe_video(input_path, fallback_codec=ctx.video_codec, fallback_container=ext)
            fps = meta.fps if meta.fps > 0 else (ctx.fps or 25.0)

            with VideoWriterPipe(
                output_path=temp_prev,
                width=meta.width,
                height=meta.height,
                fps=fps,
                codec=meta.codec,
                container=ext,
                audio_path=valid_audio,
                preset=preview_preset,
            ) as writer:
                for fidx, frame in iter_video_frames(input_path, meta=meta):
                    masked = apply_tracks_to_frame(frame, fidx, by_frame, rng=rng)
                    writer.write(masked)

            shutil.move(str(temp_prev), str(dest_preview))

        return {
            "task_id": task_id,
            "preview_path": str(dest_preview),
        }
    finally:
        if own_engine:
            eng.dispose()


def run_extract_face_embeddings(
    photo_paths: Sequence[str],
    *,
    face_detector: Any | None = None,
    face_embedder: Any | None = None,
) -> list[list[float]]:
    if not photo_paths:
        raise ValueError("Nie przekazano żadnych zdjęć twarzy reportera.")

    detector = face_detector or FaceDetector(score_threshold=FACE_SCORE_THRESHOLD)
    embedder = face_embedder or FaceEmbedder()

    embeddings: list[list[float]] = []
    for raw_path in photo_paths:
        p = Path(raw_path)
        if not p.is_file():
            raise ValueError(f"Plik zdjęcia reportera nie istnieje: {p.name}")
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError(f"Nie można odczytać obrazu ze zdjęcia: {p.name}")

        faces = detector.detect(img)
        if len(faces) == 0:
            raise ValueError(
                f"Na zdjęciu „{p.name}” nie wykryto żadnej twarzy. Wymagana jest dokładnie jedna wyraźna twarz."
            )
        if len(faces) > 1:
            raise ValueError(
                f"Na zdjęciu „{p.name}” wykryto {len(faces)} twarzy. Wymagana jest dokładnie jedna twarz na każdym zdjęciu."
            )

        emb = embedder.extract_from_box(img, faces[0].as_xywh())
        embeddings.append([float(v) for v in emb])
    return embeddings


# ---------------------------------------------------------------------------------------------
# Registered Celery tasks
# ---------------------------------------------------------------------------------------------
@celery_app.task(name="video.process_file")
def process_file(task_id: str, dek_b64: str) -> dict[str, Any]:
    return run_process_file(task_id=task_id, dek_b64=dek_b64)


@celery_app.task(name="video.track_manual_mask")
def track_manual_mask(task_id: str, track_id: str, dek_b64: str) -> dict[str, Any]:
    return run_track_manual_mask(task_id=task_id, track_id=track_id, dek_b64=dek_b64)


@celery_app.task(name="video.render_final")
def render_final(task_id: str, dek_b64: str, audio_path: str | None = None) -> dict[str, Any]:
    return run_render_final(task_id=task_id, dek_b64=dek_b64, audio_path=audio_path)


@celery_app.task(name="video.render_preview")
def render_preview(task_id: str, dek_b64: str, audio_path: str | None = None) -> dict[str, Any]:
    return run_render_preview(task_id=task_id, dek_b64=dek_b64, audio_path=audio_path)


@celery_app.task(name="video.extract_face_embeddings")
def extract_face_embeddings(photo_paths: list[str]) -> list[list[float]]:
    return run_extract_face_embeddings(photo_paths=photo_paths)
