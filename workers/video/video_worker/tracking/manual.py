"""Forward single-object tracker for editor-added manual masks (WF-22, video.track_manual_mask).

Uses OpenCV CSRT/MIL when compiled in (``opencv-contrib``), and falls back to a fast
Kalman-guided normalized cross-correlation (``cv2.matchTemplate``) tracker so manual mask
propagation works reliably in headless OpenCV builds without contrib modules.
"""

from __future__ import annotations

from typing import Any, Iterator

import cv2
import numpy as np

from video_worker.masking import clip_box
from video_worker.settings import hold_frames
from video_worker.tracking.bytetrack import KalmanBoxFilter, tlwh_to_xyah, xyah_to_tlwh


def _create_cv2_tracker() -> Any | None:
    for attr in ("TrackerCSRT_create", "TrackerMIL_create"):
        fn = getattr(cv2, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None:
        for attr in ("TrackerCSRT_create", "TrackerMIL_create"):
            fn = getattr(legacy, attr, None)
            if callable(fn):
                try:
                    return fn()
                except Exception:
                    pass
    return None


class ManualBoxTracker:
    """Tracks a single user-supplied bounding box forward across frames."""

    def __init__(
        self,
        fps: float = 25.0,
        corr_threshold: float = 0.45,
        template_alpha: float = 0.08,
    ) -> None:
        self.max_lost = hold_frames(fps)
        self.corr_threshold = float(corr_threshold)
        self.template_alpha = float(template_alpha)

        self._cv_tracker: Any | None = None
        self._kf = KalmanBoxFilter()
        self._mean: np.ndarray | None = None
        self._cov: np.ndarray | None = None
        self._template: np.ndarray | None = None
        self._box_wh: tuple[int, int] = (0, 0)
        self._lost = 0
        self._initialized = False

    def init(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> list[int]:
        fh, fw = frame_bgr.shape[:2]
        b = clip_box(box[0], box[1], box[2], box[3], fw, fh)
        if b.w < 4 or b.h < 4:
            raise ValueError("Zbyt mały obszar maski ręcznej do śledzenia.")
        self._box_wh = (b.w, b.h)
        self._mean, self._cov = self._kf.initiate(tlwh_to_xyah(b.x, b.y, b.w, b.h))
        self._lost = 0

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        self._template = gray[b.y : b.y + b.h, b.x : b.x + b.w].astype(np.float32)

        tracker = _create_cv2_tracker()
        if tracker is not None:
            try:
                ok = tracker.init(frame_bgr, (b.x, b.y, b.w, b.h))
                if ok is not False:
                    self._cv_tracker = tracker
            except Exception:
                self._cv_tracker = None

        self._initialized = True
        return [b.x, b.y, b.w, b.h]

    def update(self, frame_bgr: np.ndarray) -> tuple[bool, list[int] | None]:
        """Track into the next frame. Returns ``(active, [x, y, w, h] | None)``."""
        if not self._initialized or self._mean is None or self._cov is None:
            return False, None
        fh, fw = frame_bgr.shape[:2]

        if self._cv_tracker is not None:
            try:
                ok, rect = self._cv_tracker.update(frame_bgr)
                if ok:
                    x, y, w, h = [int(round(v)) for v in rect]
                    b = clip_box(x, y, w, h, fw, fh)
                    if b.w >= 4 and b.h >= 4:
                        self._mean, self._cov = self._kf.predict(self._mean, self._cov)
                        self._mean, self._cov = self._kf.update(
                            self._mean, self._cov, tlwh_to_xyah(b.x, b.y, b.w, b.h)
                        )
                        self._lost = 0
                        return True, [b.x, b.y, b.w, b.h]
            except Exception:
                self._cv_tracker = None

        # Kalman prediction + normalized cross-correlation search in local window
        self._mean, self._cov = self._kf.predict(self._mean, self._cov)
        px, py, pw, ph = xyah_to_tlwh(self._mean)
        tw, th = self._box_wh
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

        found = False
        if self._template is not None and tw >= 4 and th >= 4 and fw >= tw and fh >= th:
            pad_x = max(tw, 48)
            pad_y = max(th, 48)
            sx0 = max(0, int(round(px)) - pad_x)
            sy0 = max(0, int(round(py)) - pad_y)
            sx1 = min(fw, int(round(px)) + tw + pad_x)
            sy1 = min(fh, int(round(py)) + th + pad_y)
            if (sx1 - sx0) >= tw and (sy1 - sy0) >= th:
                search = gray[sy0:sy1, sx0:sx1].astype(np.float32)
                if float(self._template.std()) > 1e-3 and float(search.std()) > 1e-3:
                    res = cv2.matchTemplate(search, self._template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if float(max_val) >= self.corr_threshold:
                        nx = sx0 + int(max_loc[0])
                        ny = sy0 + int(max_loc[1])
                        b = clip_box(nx, ny, tw, th, fw, fh)
                        if b.w == tw and b.h == th:
                            self._mean, self._cov = self._kf.update(
                                self._mean, self._cov, tlwh_to_xyah(b.x, b.y, b.w, b.h)
                            )
                            patch = gray[b.y : b.y + th, b.x : b.x + tw].astype(np.float32)
                            self._template = (
                                (1.0 - self.template_alpha) * self._template
                                + self.template_alpha * patch
                            )
                            self._lost = 0
                            return True, [b.x, b.y, b.w, b.h]
                        found = True

        if not found:
            self._lost += 1
            if self._lost > self.max_lost:
                return False, None
            b = clip_box(px, py, max(pw, tw), max(ph, th), fw, fh)
            if b.w < 4 or b.h < 4:
                return False, None
            return True, [b.x, b.y, b.w, b.h]
        return False, None


def track_manual_box_sequence(
    frames: Iterator[tuple[int, np.ndarray]],
    start_frame: int,
    initial_box: tuple[int, int, int, int],
    fps: float = 25.0,
) -> list[list[int]]:
    """Propagate ``initial_box`` forward from ``start_frame`` across ``(frame_idx, frame)`` pairs.

    Returns boxes in the database contract format: ``[[frame_idx, x, y, w, h], ...]``.
    """
    tracker = ManualBoxTracker(fps=fps)
    boxes: list[list[int]] = []
    started = False
    for frame_idx, frame in frames:
        if frame_idx < start_frame:
            continue
        if not started:
            b = tracker.init(frame, initial_box)
            boxes.append([int(frame_idx), *b])
            started = True
            continue
        active, b = tracker.update(frame)
        if not active or b is None:
            break
        boxes.append([int(frame_idx), *b])
    return boxes
