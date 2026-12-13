"""Core visual anonymization pipeline shared between file worker and live RTSP service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from video_worker.detectors.embeddings import FaceEmbedder, is_reporter_match, max_cosine_similarity
from video_worker.detectors.faces import FaceDetector
from video_worker.detectors.text_plates import TextAndPlateDetector
from video_worker.masking import apply_mask, expand_box
from video_worker.settings import (
    FACE_SCORE_THRESHOLD,
    MASK_HOLD_SECONDS,
    MASK_MARGIN_PCT_FILE,
    PSEUDONYM_PREFIX,
    REPORTER_COSINE_THRESHOLD,
    REPORTER_PSEUDONYM,
    PipelineConfig,
    hold_frames,
)
from video_worker.tracking.bytetrack import ByteTracker, Detection, TrackOutput


@dataclass(frozen=True)
class MaskBox:
    category: str  # "face" | "plate" | "text"
    pseudonym: str
    x: int
    y: int
    w: int
    h: int
    is_reporter: bool
    track_id: int
    held: bool = False


@dataclass
class FrameResult:
    frame_idx: int
    frame: np.ndarray
    boxes: list[MaskBox]


@dataclass
class _TrackRecord:
    track_id: int
    category: str
    pseudonym: str
    is_reporter: bool = False
    boxes: list[list[int]] = field(default_factory=list)  # [[frame_idx, x, y, w, h], ...]
    reporter_checks: int = 0
    best_reporter_sim: float = -1.0


class VideoAnonymizerPipeline:
    """Stateful frame-by-frame anonymizer (detection -> ByteTrack -> margin -> masking).

    Designed for both:
    * Batch file tasks (``margin_pct=0.15``) via ``video.process_file``
    * Live RTSP streaming (``margin_pct=0.25``) via ``live`` service
    """

    def __init__(
        self,
        fps: float = 25.0,
        scope_face: bool = True,
        scope_txt: bool = True,
        reporter_embeddings: Sequence[Sequence[float]] | None = None,
        margin_pct: float = MASK_MARGIN_PCT_FILE,
        *,
        face_score_threshold: float = FACE_SCORE_THRESHOLD,
        reporter_threshold: float = REPORTER_COSINE_THRESHOLD,
        hold_seconds: float = MASK_HOLD_SECONDS,
        face_detect_interval: int | None = None,
        text_detect_interval: int | None = None,
        device: str | None = None,
        detect_max_width: int | None = None,
        face_detector: Any | None = None,
        face_embedder: Any | None = None,
        text_plate_detector: Any | None = None,
        rng: np.random.Generator | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        if config is not None:
            fps = config.fps
            scope_face = config.scope_face
            scope_txt = config.scope_txt
            margin_pct = config.margin_pct
            face_score_threshold = config.face_score_threshold
            reporter_threshold = config.reporter_threshold
            hold_seconds = config.hold_seconds
            text_detect_interval = config.text_detect_interval
            device = config.device

        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.scope_face = bool(scope_face)
        self.scope_txt = bool(scope_txt)
        self.margin_pct = float(margin_pct)
        self.face_score_threshold = float(face_score_threshold)
        self.reporter_threshold = float(reporter_threshold)
        self.hold_seconds = float(hold_seconds)
        self.max_lost_frames = hold_frames(self.fps, self.hold_seconds)
        if face_detect_interval is not None:
            self.face_detect_interval = max(1, int(face_detect_interval))
        else:
            try:
                self.face_detect_interval = max(1, int(os.getenv("VIDEO_FACE_DETECT_INTERVAL", "1") or "1"))
            except ValueError:
                self.face_detect_interval = 1
        if text_detect_interval is not None:
            self.text_detect_interval = max(1, int(text_detect_interval))
        else:
            try:
                self.text_detect_interval = max(1, int(os.getenv("VIDEO_TEXT_DETECT_INTERVAL", "3") or "3"))
            except ValueError:
                self.text_detect_interval = 3
        self.device = device
        self._apply_cpu_thread_limits()
        if detect_max_width is not None:
            self.detect_max_width = max(0, int(detect_max_width))
        else:
            try:
                self.detect_max_width = max(0, int(os.getenv("VIDEO_DETECT_MAX_WIDTH", "0") or "0"))
            except ValueError:
                self.detect_max_width = 0
        self.rng = rng if rng is not None else np.random.default_rng()

        self.reporter_embeddings: list[np.ndarray] = [
            np.asarray(e, dtype=np.float32) for e in (reporter_embeddings or []) if len(e) > 0
        ]

        # Lazily instantiate detectors only for active scopes unless injected
        self._face_detector = face_detector
        self._face_embedder = face_embedder
        self._text_plate_detector = text_plate_detector

        self._init_trackers()

    def _apply_cpu_thread_limits(self) -> None:
        raw_threads = os.getenv("TORCH_NUM_THREADS") or os.getenv("OMP_NUM_THREADS")
        if not raw_threads:
            return
        try:
            n_threads = max(1, int(raw_threads))
        except ValueError:
            return
        try:
            cv2.setNumThreads(n_threads)
        except Exception:
            pass
        try:
            import torch  # type: ignore

            torch.set_num_threads(n_threads)
        except Exception:
            pass

    def _init_trackers(self) -> None:
        self._face_tracker = ByteTracker(
            category="face",
            max_lost_frames=self.max_lost_frames,
            high_thresh=max(0.5, self.face_score_threshold),
            new_track_thresh=self.face_score_threshold,
        )
        self._plate_tracker = ByteTracker(
            category="plate",
            max_lost_frames=self.max_lost_frames,
            high_thresh=0.45,
            new_track_thresh=0.25,
        )
        self._text_tracker = ByteTracker(
            category="text",
            max_lost_frames=self.max_lost_frames,
            high_thresh=0.45,
            new_track_thresh=0.25,
        )
        self._records: dict[tuple[str, int], _TrackRecord] = {}
        self._counters: dict[str, int] = {"face": 0, "plate": 0, "text": 0}
        self._frames_processed = 0

    def reset(self) -> None:
        """Reset tracking state, pseudonyms, and frame statistics for a fresh stream/file."""
        self._init_trackers()

    @property
    def face_detector(self) -> FaceDetector:
        if self._face_detector is None:
            self._face_detector = FaceDetector(
                score_threshold=self.face_score_threshold,
                device=self.device,
            )
        return self._face_detector

    @property
    def face_embedder(self) -> FaceEmbedder:
        if self._face_embedder is None:
            self._face_embedder = FaceEmbedder(device=self.device)
        return self._face_embedder

    @property
    def text_plate_detector(self) -> TextAndPlateDetector:
        if self._text_plate_detector is None:
            self._text_plate_detector = TextAndPlateDetector()
        return self._text_plate_detector

    def _next_pseudonym(self, category: str) -> str:
        self._counters[category] = self._counters.get(category, 0) + 1
        prefix = PSEUDONYM_PREFIX.get(category, "Obiekt")
        return f"{prefix} {self._counters[category]}"

    def _get_or_create_record(
        self,
        category: str,
        track_out: TrackOutput,
        frame_bgr: np.ndarray,
    ) -> _TrackRecord:
        key = (category, track_out.track_id)
        rec = self._records.get(key)

        if category == "face" and self.reporter_embeddings:
            # Verify reporter on initial detection and re-check periodically if not yet matched
            should_check = (not track_out.held) and (
                rec is None
                or (not rec.is_reporter and rec.reporter_checks < 6 and (len(rec.boxes) % 5 == 0))
            )
            if should_check:
                emb = self.face_embedder.extract_from_box(
                    frame_bgr, (track_out.x, track_out.y, track_out.w, track_out.h)
                )
                sim = max_cosine_similarity(emb, self.reporter_embeddings)
                matched = is_reporter_match(emb, self.reporter_embeddings, self.reporter_threshold)
                if rec is None:
                    if matched:
                        rec = _TrackRecord(
                            track_id=track_out.track_id,
                            category="face",
                            pseudonym=REPORTER_PSEUDONYM,
                            is_reporter=True,
                            reporter_checks=1,
                            best_reporter_sim=sim,
                        )
                    else:
                        rec = _TrackRecord(
                            track_id=track_out.track_id,
                            category="face",
                            pseudonym=self._next_pseudonym("face"),
                            is_reporter=False,
                            reporter_checks=1,
                            best_reporter_sim=sim,
                        )
                    self._records[key] = rec
                    return rec
                rec.reporter_checks += 1
                rec.best_reporter_sim = max(rec.best_reporter_sim, sim)
                if matched:
                    rec.is_reporter = True
                    rec.pseudonym = REPORTER_PSEUDONYM
                return rec

        if rec is None:
            rec = _TrackRecord(
                track_id=track_out.track_id,
                category=category,
                pseudonym=self._next_pseudonym(category),
                is_reporter=False,
            )
            self._records[key] = rec
        return rec

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int | None = None,
    ) -> FrameResult:
        """Detect, track, expand by ``margin_pct``, and irreversibly mask ``frame_bgr``.

        Never modifies the caller's ``frame_bgr`` array in place; returns a masked copy.
        """
        if frame_idx is None:
            frame_idx = self._frames_processed
        fh, fw = frame_bgr.shape[:2]
        out_frame = frame_bgr.copy()
        frame_boxes: list[MaskBox] = []

        # Optional downscaled copy strictly for faster CPU inference (PDF Section 12);
        # coordinates are scaled back to full resolution before tracking & masking.
        det_frame = frame_bgr
        scale_x = 1.0
        scale_y = 1.0
        if self.detect_max_width > 0 and fw > self.detect_max_width:
            det_w = self.detect_max_width
            det_h = max(16, int(round(fh * (det_w / float(fw)))))
            det_frame = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
            scale_x = fw / float(det_w)
            scale_y = fh / float(det_h)

        # 1. Faces (WF-10, WF-11, NF-01)
        if self.scope_face:
            run_face_det = (frame_idx % self.face_detect_interval == 0)
            if run_face_det:
                raw_faces = self.face_detector.detect(det_frame)
                face_dets = [
                    Detection(
                        d.x * scale_x,
                        d.y * scale_y,
                        d.w * scale_x,
                        d.h * scale_y,
                        d.score,
                        category="face",
                    )
                    for d in raw_faces
                ]
                face_tracks = self._face_tracker.update(face_dets, frame_idx)
            else:
                face_tracks = self._face_tracker.predict(frame_idx)
            for t in face_tracks:
                rec = self._get_or_create_record("face", t, frame_bgr)
                exp = expand_box(t.x, t.y, t.w, t.h, self.margin_pct, fw, fh)
                if exp.w <= 0 or exp.h <= 0:
                    continue
                rec.boxes.append([int(frame_idx), exp.x, exp.y, exp.w, exp.h])
                # Safety-first (WF-11): mask every face unless verified as reporter (>= 0.5)
                if not rec.is_reporter:
                    apply_mask(out_frame, "face", exp, rng=self.rng)
                frame_boxes.append(
                    MaskBox(
                        category="face",
                        pseudonym=rec.pseudonym,
                        x=exp.x,
                        y=exp.y,
                        w=exp.w,
                        h=exp.h,
                        is_reporter=rec.is_reporter,
                        track_id=t.track_id,
                        held=t.held,
                    )
                )

        # 2. License plates & scene text (WF-12, WF-13, NF-02, NF-03)
        if self.scope_txt:
            run_txt_det = (frame_idx % self.text_detect_interval == 0)
            if run_txt_det:
                plate_dets_raw, text_dets_raw = self.text_plate_detector.detect(det_frame)
                plate_dets = [
                    Detection(
                        d.x * scale_x,
                        d.y * scale_y,
                        d.w * scale_x,
                        d.h * scale_y,
                        d.score,
                        category=d.category,
                    )
                    for d in plate_dets_raw
                ]
                text_dets = [
                    Detection(
                        d.x * scale_x,
                        d.y * scale_y,
                        d.w * scale_x,
                        d.h * scale_y,
                        d.score,
                        category=d.category,
                    )
                    for d in text_dets_raw
                ]
                plate_tracks = self._plate_tracker.update(plate_dets, frame_idx)
                text_tracks = self._text_tracker.update(text_dets, frame_idx)
            else:
                plate_tracks = self._plate_tracker.predict(frame_idx)
                text_tracks = self._text_tracker.predict(frame_idx)

            for cat, tracks in (("plate", plate_tracks), ("text", text_tracks)):
                for t in tracks:
                    rec = self._get_or_create_record(cat, t, frame_bgr)
                    exp = expand_box(t.x, t.y, t.w, t.h, self.margin_pct, fw, fh)
                    if exp.w <= 0 or exp.h <= 0:
                        continue
                    rec.boxes.append([int(frame_idx), exp.x, exp.y, exp.w, exp.h])
                    apply_mask(out_frame, cat, exp, rng=self.rng)
                    frame_boxes.append(
                        MaskBox(
                            category=cat,
                            pseudonym=rec.pseudonym,
                            x=exp.x,
                            y=exp.y,
                            w=exp.w,
                            h=exp.h,
                            is_reporter=False,
                            track_id=t.track_id,
                            held=t.held,
                        )
                    )

        self._frames_processed += 1
        return FrameResult(frame_idx=int(frame_idx), frame=out_frame, boxes=frame_boxes)

    def stats(self) -> dict[str, int]:
        """Return unique anonymized object counts and total frames processed."""
        faces = sum(
            1
            for r in self._records.values()
            if r.category == "face" and not r.is_reporter and len(r.boxes) > 0
        )
        plates = sum(
            1 for r in self._records.values() if r.category == "plate" and len(r.boxes) > 0
        )
        texts = sum(
            1 for r in self._records.values() if r.category == "text" and len(r.boxes) > 0
        )
        return {
            "faces": faces,
            "plates": plates,
            "texts": texts,
            "frames": self._frames_processed,
        }

    def export_tracks(self) -> list[dict[str, Any]]:
        """Export tracks in the PostgreSQL ``tracks`` table contract shape."""
        out: list[dict[str, Any]] = []
        for rec in self._records.values():
            if not rec.boxes:
                continue
            out.append(
                {
                    "category": rec.category,
                    "pseudonym": rec.pseudonym,
                    "is_reporter": bool(rec.is_reporter),
                    "boxes": rec.boxes,
                    "source": "auto",
                    # Reporter tracks are stored for review UI transparency with enabled=False
                    "enabled": not rec.is_reporter,
                }
            )
        return out


def apply_tracks_to_frame(
    frame_bgr: np.ndarray,
    frame_idx: int,
    tracks_by_frame: dict[int, list[tuple[str, tuple[int, int, int, int]]]],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render all enabled masks for ``frame_idx`` onto a copy of ``frame_bgr``."""
    out = frame_bgr.copy()
    for category, box in tracks_by_frame.get(frame_idx, ()):
        apply_mask(out, category, box, rng=rng)
    return out


def index_tracks_by_frame(
    tracks: Sequence[dict[str, Any]],
) -> dict[int, list[tuple[str, tuple[int, int, int, int]]]]:
    """Build ``frame_idx -> [(category, (x, y, w, h)), ...]`` from DB track rows."""
    by_frame: dict[int, list[tuple[str, tuple[int, int, int, int]]]] = {}
    for tr in tracks:
        if not tr.get("enabled", True):
            continue
        cat = str(tr["category"])
        for entry in tr.get("boxes") or []:
            if len(entry) < 5:
                continue
            fidx, x, y, w, h = int(entry[0]), int(entry[1]), int(entry[2]), int(entry[3]), int(entry[4])
            by_frame.setdefault(fidx, []).append((cat, (x, y, w, h)))
    return by_frame
