"""Tests for ByteTrack >= 0.5 s hold (WF-14), pseudonyms (WF-20), reporter matching (WF-11), and margins."""

from __future__ import annotations

import math

import numpy as np
import pytest

from video_worker.detectors.faces import FaceDetection
from video_worker.pipeline import VideoAnonymizerPipeline
from video_worker.settings import MASK_MARGIN_PCT_FILE, MASK_MARGIN_PCT_LIVE, hold_frames
from video_worker.tracking.bytetrack import ByteTracker, Detection


@pytest.mark.parametrize(
    ("fps", "expected_min_frames"),
    [
        (25.0, 13),
        (30.0, 15),
        (29.97, 15),
        (60.0, 30),
        (24.0, 12),
    ],
)
def test_hold_frames_at_least_half_second(fps: float, expected_min_frames: int) -> None:
    hf = hold_frames(fps, 0.5)
    assert hf == expected_min_frames
    assert hf / fps >= 0.5 - 1e-9


def test_bytetrack_holds_mask_at_least_half_second_after_loss() -> None:
    """WF-14: after detector loses an object, mask stays active for >= 0.5 s (ceil(0.5*fps) frames)."""
    fps = 30.0
    max_lost = hold_frames(fps, 0.5)  # 15 frames
    tracker = ByteTracker(category="face", max_lost_frames=max_lost)

    # Track object moving gently for frames 0..4
    for f in range(5):
        out = tracker.update([Detection(100 + f * 4, 100, 80, 80, score=0.85, category="face")], f)
        assert len(out) == 1
        assert out[0].track_id == 1
        assert out[0].held is False

    # Detector misses object for `max_lost` consecutive frames (frames 5..19): MUST stay held!
    for offset in range(1, max_lost + 1):
        f = 4 + offset
        out = tracker.update([], f)
        assert len(out) == 1, f"Mask dropped too early at lost frame {offset}/{max_lost}"
        assert out[0].track_id == 1
        assert out[0].held is True
        assert out[0].frames_since_update == offset

    # Frame max_lost + 1 after last detection -> track expires
    out_after = tracker.update([], 4 + max_lost + 1)
    assert len(out_after) == 0


def test_bytetrack_reassociates_same_id_and_handles_low_score_detections() -> None:
    tracker = ByteTracker(category="face", max_lost_frames=15, high_thresh=0.5, new_track_thresh=0.3)

    out0 = tracker.update([Detection(200, 150, 90, 90, score=0.9, category="face")], 0)
    tid = out0[0].track_id

    # Low-confidence detection (0.35 < 0.5) should still match the active track via second stage
    out1 = tracker.update([Detection(204, 151, 90, 90, score=0.35, category="face")], 1)
    assert len(out1) == 1
    assert out1[0].track_id == tid
    assert out1[0].held is False

    # Brief 5-frame occlusion, then re-detection keeps the same track_id
    for f in range(2, 7):
        tracker.update([], f)
    out7 = tracker.update([Detection(220, 155, 90, 90, score=0.85, category="face")], 7)
    assert len(out7) == 1
    assert out7[0].track_id == tid
    assert out7[0].held is False


class _StubFaceDetector:
    def __init__(self, per_frame: dict[int, list[FaceDetection]]) -> None:
        self.per_frame = per_frame
        self._call = 0

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        res = self.per_frame.get(self._call, [])
        self._call += 1
        return res


class _StubEmbedder:
    """Returns a reporter vector if x < 200, otherwise an orthogonal bystander vector."""

    def __init__(self, reporter_vec: list[float], bystander_vec: list[float]) -> None:
        self.reporter_vec = reporter_vec
        self.bystander_vec = bystander_vec

    def extract_from_box(self, frame_bgr: np.ndarray, box: tuple[float, float, float, float]) -> list[float]:
        return self.reporter_vec if box[0] < 200 else self.bystander_vec


class _StubTextPlateDetector:
    def detect(self, frame_bgr: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        plates = [Detection(50, 350, 140, 32, score=0.9, category="plate")]
        texts = [Detection(400, 30, 160, 28, score=0.85, category="text")]
        return plates, texts


def test_pipeline_reporter_unmasked_bystander_masked_and_pseudonyms() -> None:
    rep_vec = [1.0] + [0.0] * 511
    other_vec = [0.0, 1.0] + [0.0] * 510  # cosine = 0.0 < 0.5

    faces_by_frame = {
        0: [FaceDetection(60, 80, 100, 100, 0.9), FaceDetection(360, 80, 100, 100, 0.85)],
        1: [FaceDetection(62, 80, 100, 100, 0.9), FaceDetection(362, 80, 100, 100, 0.85)],
        # Frame 2: detector misses both faces -> ByteTrack must hold them!
        2: [],
    }
    pipe = VideoAnonymizerPipeline(
        fps=25.0,
        scope_face=True,
        scope_txt=True,
        reporter_embeddings=[rep_vec],
        margin_pct=MASK_MARGIN_PCT_FILE,
        face_detector=_StubFaceDetector(faces_by_frame),
        face_embedder=_StubEmbedder(rep_vec, other_vec),
        text_plate_detector=_StubTextPlateDetector(),
        rng=np.random.default_rng(42),
    )

    base = np.full((480, 640, 3), 180, dtype=np.uint8)
    r0 = pipe.process_frame(base)
    r1 = pipe.process_frame(base)
    r2 = pipe.process_frame(base)

    # Input frame must never be mutated
    assert np.all(base == 180)

    # Frame 0: reporter box NOT masked; bystander box IS pixelated+noise; plate & text solid dark
    rep_box = [b for b in r0.boxes if b.is_reporter][0]
    bystander_box = [b for b in r0.boxes if b.category == "face" and not b.is_reporter][0]
    plate_box = [b for b in r0.boxes if b.category == "plate"][0]
    text_box = [b for b in r0.boxes if b.category == "text"][0]

    assert rep_box.pseudonym == "Reporter"
    assert bystander_box.pseudonym == "Osoba 1"
    assert plate_box.pseudonym == "Tablica 1"
    assert text_box.pseudonym == "Tekst 1"

    # Reporter pixels preserved
    rep_roi = r0.frame[rep_box.y : rep_box.y + rep_box.h, rep_box.x : rep_box.x + rep_box.w]
    assert np.all(rep_roi == 180)

    # Bystander pixels altered
    by_roi = r0.frame[
        bystander_box.y : bystander_box.y + bystander_box.h,
        bystander_box.x : bystander_box.x + bystander_box.w,
    ]
    assert not np.all(by_roi == 180)

    # Plate & text masked solid dark
    assert int(r0.frame[plate_box.y + 5, plate_box.x + 5, 0]) == 16
    assert int(r0.frame[text_box.y + 5, text_box.x + 5, 0]) == 16

    # Frame 2 (detection missed): held bystander mask still present!
    assert any(b.pseudonym == "Osoba 1" and b.held for b in r2.boxes)

    # Stats: reporter NOT counted in masked faces
    st = pipe.stats()
    assert st == {"faces": 1, "plates": 1, "texts": 1, "frames": 3}

    # Exported DB tracks: reporter has enabled=False, others enabled=True
    exported = pipe.export_tracks()
    rep_rec = [t for t in exported if t["is_reporter"]][0]
    by_rec = [t for t in exported if t["pseudonym"] == "Osoba 1"][0]
    assert rep_rec["enabled"] is False
    assert by_rec["enabled"] is True
    assert len(by_rec["boxes"]) == 3


def test_pipeline_live_margin_25_pct_wider_than_file_15_pct() -> None:
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    det = {0: [FaceDetection(200, 150, 100, 100, 0.9)]}

    p_file = VideoAnonymizerPipeline(
        fps=30.0,
        scope_face=True,
        scope_txt=False,
        margin_pct=MASK_MARGIN_PCT_FILE,
        face_detector=_StubFaceDetector(det),
        rng=np.random.default_rng(1),
    )
    p_live = VideoAnonymizerPipeline(
        fps=30.0,
        scope_face=True,
        scope_txt=False,
        margin_pct=MASK_MARGIN_PCT_LIVE,
        face_detector=_StubFaceDetector(det),
        rng=np.random.default_rng(1),
    )

    bf = p_file.process_frame(frame).boxes[0]
    bl = p_live.process_frame(frame).boxes[0]
    assert (bf.w, bf.h) == (130, 130)  # 100 * (1 + 2 * 0.15)
    assert (bl.w, bl.h) == (150, 150)  # 100 * (1 + 2 * 0.25)
    assert bl.w > bf.w and bl.h > bf.h
