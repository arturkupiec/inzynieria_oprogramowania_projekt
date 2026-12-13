"""Object tracking primitives: pure-Python ByteTrack (MIT) and manual mask forward tracker."""

from video_worker.tracking.bytetrack import ByteTracker, Detection, KalmanBoxFilter, STrack, TrackOutput
from video_worker.tracking.manual import ManualBoxTracker, track_manual_box_sequence

__all__ = [
    "ByteTracker",
    "Detection",
    "KalmanBoxFilter",
    "ManualBoxTracker",
    "STrack",
    "TrackOutput",
    "track_manual_box_sequence",
]
