"""Default processing parameters for the video worker (PDF section 7.3)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

# --- PDF 7.3 defaults -------------------------------------------------------
FACE_SCORE_THRESHOLD = 0.3  # NF-01: low threshold, prefer recall
REPORTER_COSINE_THRESHOLD = 0.5  # WF-11: >= 0.5 -> reporter (not masked)
MASK_MARGIN_PCT_FILE = 0.15  # +15% of object size on every side
MASK_MARGIN_PCT_LIVE = 0.25  # +25% for live streams
MASK_HOLD_SECONDS = 0.5  # WF-14: keep the mask >= 0.5 s after detection loss
PIXELATE_MIN_BLOCK = 16  # block = max(16, w // 8)
PIXELATE_BLOCK_DIVISOR = 8
EMBEDDING_DIM = 512

# Video encoding (PDF 7.3): codec as in the source.
H264_CRF = 18
HEVC_CRF = 20
X26X_PRESET = "medium"

# Pseudonym prefixes (WF-20)
PSEUDONYM_PREFIX = {"face": "Osoba", "plate": "Tablica", "text": "Tekst"}
REPORTER_PSEUDONYM = "Reporter"


def hold_frames(fps: float, seconds: float = MASK_HOLD_SECONDS) -> int:
    """Number of frames for which a lost track keeps being masked: ceil(seconds * fps), at least 1."""
    if not fps or fps <= 0 or math.isnan(fps):
        fps = 25.0
    return max(1, int(math.ceil(seconds * fps - 1e-9)))


def models_dir() -> Path:
    return Path(os.getenv("VIDEO_MODELS_DIR", "/models/video"))


@dataclass
class PipelineConfig:
    """Tunable parameters of :class:`video_worker.pipeline.VideoAnonymizerPipeline`."""

    fps: float = 25.0
    scope_face: bool = True
    scope_txt: bool = True
    margin_pct: float = MASK_MARGIN_PCT_FILE
    face_score_threshold: float = FACE_SCORE_THRESHOLD
    reporter_threshold: float = REPORTER_COSINE_THRESHOLD
    hold_seconds: float = MASK_HOLD_SECONDS
    # Text/plate detection is expensive; run it every N frames (tracks are held in between).
    text_detect_interval: int = 3
    # How many embedding samples are collected per face track for reporter verification.
    reporter_samples: int = 5
    reporter_sample_every: int = 5
    device: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def hold_frames(self) -> int:
        return hold_frames(self.fps, self.hold_seconds)
