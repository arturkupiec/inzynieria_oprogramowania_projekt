"""ReportersWatch video anonymization worker package."""

from video_worker.celery_app import celery_app
from video_worker.detectors import (
    FaceDetection,
    FaceDetector,
    FaceEmbedder,
    TextAndPlateDetector,
    cosine_similarity,
    max_cosine_similarity,
)
from video_worker.masking import (
    Box,
    apply_mask,
    expand_box,
    pixelate_block_size,
    pixelate_with_noise,
    solid_fill,
)
from video_worker.pipeline import (
    FrameResult,
    MaskBox,
    VideoAnonymizerPipeline,
    apply_tracks_to_frame,
    index_tracks_by_frame,
)
from video_worker.settings import (
    FACE_SCORE_THRESHOLD,
    MASK_HOLD_SECONDS,
    MASK_MARGIN_PCT_FILE,
    MASK_MARGIN_PCT_LIVE,
    REPORTER_COSINE_THRESHOLD,
    PipelineConfig,
    hold_frames,
)
from video_worker.tracking import ByteTracker, Detection, ManualBoxTracker, TrackOutput

__all__ = [
    "Box",
    "ByteTracker",
    "Detection",
    "FACE_SCORE_THRESHOLD",
    "FaceDetection",
    "FaceDetector",
    "FaceEmbedder",
    "FrameResult",
    "MASK_HOLD_SECONDS",
    "MASK_MARGIN_PCT_FILE",
    "MASK_MARGIN_PCT_LIVE",
    "ManualBoxTracker",
    "MaskBox",
    "PipelineConfig",
    "REPORTER_COSINE_THRESHOLD",
    "TextAndPlateDetector",
    "TrackOutput",
    "VideoAnonymizerPipeline",
    "apply_mask",
    "apply_tracks_to_frame",
    "celery_app",
    "cosine_similarity",
    "expand_box",
    "hold_frames",
    "index_tracks_by_frame",
    "max_cosine_similarity",
    "pixelate_block_size",
    "pixelate_with_noise",
    "solid_fill",
]
