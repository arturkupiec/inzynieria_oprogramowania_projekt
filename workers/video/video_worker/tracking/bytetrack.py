"""Pure-Python ByteTrack implementation (MIT, written from scratch for this project).

ByteTrack (Zhang et al., 2022) associates *every* detection box, not only the high-confidence ones:
1. Kalman-predict all tracks to the current frame.
2. First association: high-score detections <-> tracked + lost tracks, IoU cost, Hungarian
   assignment (``scipy.optimize.linear_sum_assignment``).
3. Second association: low-score detections <-> remaining *tracked* tracks.
4. Unmatched detections above ``new_track_thresh`` start new tracks (recall-first: the face
   threshold is 0.3, so every reported detection may start a track).
5. Tracks without a match become *lost*; while lost for at most ``max_lost_frames`` frames they
   are still reported (``held=True``) with their Kalman-predicted box so the mask stays in place
   for >= 0.5 s after the detector misses the object (WF-14).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

try:  # SciPy is a hard dependency in production; keep a tiny greedy fallback for minimal envs.
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover - exercised only without scipy
    _lsa = None


# ---------------------------------------------------------------------------------------------
# Detections / outputs
# ---------------------------------------------------------------------------------------------
@dataclass
class Detection:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    category: str = "face"
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def tlbr(self) -> np.ndarray:
        return np.array([self.x, self.y, self.x + self.w, self.y + self.h], dtype=np.float64)


@dataclass
class TrackOutput:
    track_id: int
    category: str
    x: float
    y: float
    w: float
    h: float
    score: float
    held: bool  # True when the object was not detected in this frame (mask is being held)
    frames_since_update: int


# ---------------------------------------------------------------------------------------------
# Kalman filter (constant velocity, state = [cx, cy, a, h, vcx, vcy, va, vh])
# ---------------------------------------------------------------------------------------------
class KalmanBoxFilter:
    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion = np.eye(2 * ndim)
        for i in range(ndim):
            self._motion[i, ndim + i] = dt
        self._update = np.eye(ndim, 2 * ndim)
        self._std_pos = 1.0 / 20
        self._std_vel = 1.0 / 160

    def initiate(self, xyah: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[xyah, np.zeros(4)]
        h = max(float(xyah[3]), 1.0)
        std = [
            2 * self._std_pos * h,
            2 * self._std_pos * h,
            1e-2,
            2 * self._std_pos * h,
            10 * self._std_vel * h,
            10 * self._std_vel * h,
            1e-5,
            10 * self._std_vel * h,
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(float(mean[3]), 1.0)
        std = [
            self._std_pos * h,
            self._std_pos * h,
            1e-2,
            self._std_pos * h,
            self._std_vel * h,
            self._std_vel * h,
            1e-5,
            self._std_vel * h,
        ]
        q = np.diag(np.square(std))
        mean = self._motion @ mean
        cov = self._motion @ cov @ self._motion.T + q
        return mean, cov

    def update(
        self, mean: np.ndarray, cov: np.ndarray, xyah: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        h = max(float(mean[3]), 1.0)
        std = [self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h]
        r = np.diag(np.square(std))
        proj_mean = self._update @ mean
        proj_cov = self._update @ cov @ self._update.T + r
        gain = np.linalg.solve(proj_cov, (cov @ self._update.T).T).T
        mean = mean + gain @ (xyah - proj_mean)
        cov = cov - gain @ proj_cov @ gain.T
        return mean, cov


def tlwh_to_xyah(x: float, y: float, w: float, h: float) -> np.ndarray:
    h = max(float(h), 1e-3)
    return np.array([x + w / 2.0, y + h / 2.0, w / h, h], dtype=np.float64)


def xyah_to_tlwh(xyah: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, a, h = (float(v) for v in xyah[:4])
    h = max(h, 1.0)
    w = max(a * h, 1.0)
    return cx - w / 2.0, cy - h / 2.0, w, h


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two sets of boxes in tlbr format, shapes (N,4) and (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)[:, None, :]
    b = np.asarray(b, dtype=np.float64)[None, :, :]
    ix0 = np.maximum(a[..., 0], b[..., 0])
    iy0 = np.maximum(a[..., 1], b[..., 1])
    ix1 = np.minimum(a[..., 2], b[..., 2])
    iy1 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def linear_assignment(cost: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment on ``cost``; pairs with cost > thresh are rejected."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    matches: list[tuple[int, int]] = []
    if _lsa is not None:
        rows, cols = _lsa(cost)
        pairs = zip(rows.tolist(), cols.tolist())
    else:  # greedy fallback
        order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
        used_r: set[int] = set()
        used_c: set[int] = set()
        pairs_l = []
        for r, c in order:
            if r in used_r or c in used_c:
                continue
            used_r.add(int(r))
            used_c.add(int(c))
            pairs_l.append((int(r), int(c)))
        pairs = iter(pairs_l)
    for r, c in pairs:
        if cost[r, c] <= thresh:
            matches.append((r, c))
    mr = {m[0] for m in matches}
    mc = {m[1] for m in matches}
    return (
        matches,
        [i for i in range(cost.shape[0]) if i not in mr],
        [j for j in range(cost.shape[1]) if j not in mc],
    )


# ---------------------------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------------------------
class STrack:
    _kf = KalmanBoxFilter()

    def __init__(self, track_id: int, det: Detection, frame_idx: int) -> None:
        self.track_id = track_id
        self.category = det.category
        self.score = float(det.score)
        self.mean, self.cov = self._kf.initiate(tlwh_to_xyah(det.x, det.y, det.w, det.h))
        self.start_frame = frame_idx
        self.last_update_frame = frame_idx
        self.hits = 1
        self.last_detection = det
        self.payload: dict[str, Any] = dict(det.payload)
        self._last_tlwh = (float(det.x), float(det.y), float(det.w), float(det.h))

    # -- state ---------------------------------------------------------------------------
    def predict(self) -> None:
        mean = self.mean.copy()
        if self.last_update_frame < getattr(self, "_current_frame", self.last_update_frame):
            mean[7] = 0.0  # do not let the height drift while the object is lost
        self.mean, self.cov = self._kf.predict(mean, self.cov)

    def update(self, det: Detection, frame_idx: int) -> None:
        self.mean, self.cov = self._kf.update(self.mean, self.cov, tlwh_to_xyah(det.x, det.y, det.w, det.h))
        self.score = float(det.score)
        self.last_update_frame = frame_idx
        self.hits += 1
        self.last_detection = det
        self.payload.update(det.payload)
        self._last_tlwh = (float(det.x), float(det.y), float(det.w), float(det.h))

    @property
    def tlwh(self) -> tuple[float, float, float, float]:
        return xyah_to_tlwh(self.mean)

    @property
    def tlbr(self) -> np.ndarray:
        x, y, w, h = self.tlwh
        return np.array([x, y, x + w, y + h], dtype=np.float64)

    def output(self, frame_idx: int) -> TrackOutput:
        fsu = frame_idx - self.last_update_frame
        if fsu == 0:
            # Detected in this frame: report the filtered box, but never smaller than the raw
            # detection (recall-first; the union keeps the whole object covered).
            kx, ky, kw, kh = self.tlwh
            dx, dy, dw, dh = self._last_tlwh
            x0, y0 = min(kx, dx), min(ky, dy)
            x1, y1 = max(kx + kw, dx + dw), max(ky + kh, dy + dh)
            x, y, w, h = x0, y0, x1 - x0, y1 - y0
        else:
            x, y, w, h = self.tlwh
        return TrackOutput(self.track_id, self.category, x, y, w, h, self.score, fsu > 0, fsu)


class ByteTracker:
    """Multi-object tracker for a single category.

    ``max_lost_frames`` must be ``ceil(0.5 * fps)`` (or more) to satisfy WF-14.
    """

    def __init__(
        self,
        category: str,
        max_lost_frames: int,
        high_thresh: float = 0.5,
        new_track_thresh: float = 0.3,
        match_iou_first: float = 0.2,
        match_iou_second: float = 0.3,
        id_counter: Iterable[int] | None = None,
    ) -> None:
        self.category = category
        self.max_lost_frames = int(max(1, max_lost_frames))
        self.high_thresh = high_thresh
        self.new_track_thresh = new_track_thresh
        self.match_iou_first = match_iou_first
        self.match_iou_second = match_iou_second
        self._ids = iter(id_counter) if id_counter is not None else itertools.count(1)
        self.tracks: list[STrack] = []
        self.removed: list[STrack] = []
        self._frame: int | None = None

    # -- helpers -------------------------------------------------------------------------
    def _advance(self, frame_idx: int) -> None:
        if self._frame is None:
            self._frame = frame_idx
            return
        steps = max(0, frame_idx - self._frame)
        for _ in range(steps):
            for t in self.tracks:
                t._current_frame = frame_idx
                t.predict()
        self._frame = frame_idx

    def _prune(self, frame_idx: int) -> list[STrack]:
        keep, gone = [], []
        for t in self.tracks:
            (gone if frame_idx - t.last_update_frame > self.max_lost_frames else keep).append(t)
        self.tracks = keep
        self.removed.extend(gone)
        return gone

    def _outputs(self, frame_idx: int) -> list[TrackOutput]:
        return [t.output(frame_idx) for t in self.tracks]

    # -- public API ----------------------------------------------------------------------
    def predict(self, frame_idx: int) -> list[TrackOutput]:
        """Advance to ``frame_idx`` on a frame where the detector was not run (no loss counted
        beyond the elapsed frames). Returns the active (incl. held) tracks."""
        self._advance(frame_idx)
        self._prune(frame_idx)
        return self._outputs(frame_idx)

    def update(self, detections: list[Detection], frame_idx: int) -> list[TrackOutput]:
        self._advance(frame_idx)
        dets = [d for d in detections if d.w > 1 and d.h > 1]
        high = [d for d in dets if d.score >= self.high_thresh]
        low = [d for d in dets if d.score < self.high_thresh]

        pool = list(self.tracks)
        # 1st association: high detections vs all tracks (tracked + lost)
        cost = 1.0 - iou_matrix(np.array([t.tlbr for t in pool]), np.array([d.tlbr for d in high]))
        m1, u_tracks, u_high = linear_assignment(cost, 1.0 - self.match_iou_first)
        for ti, di in m1:
            pool[ti].update(high[di], frame_idx)
        remaining = [pool[i] for i in u_tracks]
        # 2nd association: low detections vs remaining tracks that were tracked in the last frame
        recent = [t for t in remaining if frame_idx - t.last_update_frame <= 1]
        cost2 = 1.0 - iou_matrix(np.array([t.tlbr for t in recent]), np.array([d.tlbr for d in low]))
        m2, _u2, u_low = linear_assignment(cost2, 1.0 - self.match_iou_second)
        for ti, di in m2:
            recent[ti].update(low[di], frame_idx)
        # New tracks from every unmatched detection above new_track_thresh (recall-first)
        for d in [high[i] for i in u_high] + [low[i] for i in u_low]:
            if d.score >= self.new_track_thresh:
                self.tracks.append(STrack(next(self._ids), d, frame_idx))
        self._prune(frame_idx)
        return self._outputs(frame_idx)

    def active_tracks(self) -> list[STrack]:
        return list(self.tracks)

    def all_tracks(self) -> list[STrack]:
        return self.removed + self.tracks
