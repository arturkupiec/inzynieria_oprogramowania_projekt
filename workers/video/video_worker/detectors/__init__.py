"""Visual detectors (faces, face embeddings, license plates, scene text) using commercial-friendly licenses."""

from video_worker.detectors.embeddings import FaceEmbedder, cosine_similarity, max_cosine_similarity
from video_worker.detectors.faces import FaceDetector, FaceDetection
from video_worker.detectors.text_plates import TextAndPlateDetector

__all__ = [
    "FaceDetection",
    "FaceDetector",
    "FaceEmbedder",
    "TextAndPlateDetector",
    "cosine_similarity",
    "max_cosine_similarity",
]
