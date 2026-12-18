"""Commercial-license face detector (NF-01, WF-10).

Supported backends (all MIT / Apache 2.0 / BSD):
1. OpenCV YuNet (``cv2.FaceDetectorYN``, MIT) when ``face_detection_yunet_2023mar.onnx`` is
   present in ``VIDEO_MODELS_DIR``.
2. ``facenet-pytorch`` MTCNN (MIT, weights bundled in the package — works fully offline).
3. OpenCV Haar cascades (frontal + profile, Apache 2.0) / OpenCV DNN res10 SSD (Apache 2.0)
   when running in minimal environments without PyTorch or YuNet ONNX weights.

All backends honor ``score_threshold=0.3`` (PDF 7.3) to prioritize recall on frontal, profile,
and partially occluded faces.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from shared.config import get_device
from video_worker.settings import FACE_SCORE_THRESHOLD, models_dir

logger = logging.getLogger(__name__)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
DNN_PROTO_FILENAME = "deploy.prototxt"
DNN_WEIGHTS_FILENAME = "res10_300x300_ssd_iter_140000.caffemodel"


@dataclass
class FaceDetection:
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: list[tuple[float, float]] | None = None

    def as_xywh(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


def _nms_faces(dets: list[FaceDetection], iou_thresh: float = 0.45) -> list[FaceDetection]:
    if len(dets) <= 1:
        return dets
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[FaceDetection] = []
    for cand in dets:
        cx1, cy1, cx2, cy2 = cand.x, cand.y, cand.x + cand.w, cand.y + cand.h
        ca = max(0.0, cand.w) * max(0.0, cand.h)
        duplicate = False
        for k in kept:
            ix1 = max(cx1, k.x)
            iy1 = max(cy1, k.y)
            ix2 = min(cx2, k.x + k.w)
            iy2 = min(cy2, k.y + k.h)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            ka = max(0.0, k.w) * max(0.0, k.h)
            union = ca + ka - inter
            if union > 0 and (inter / union) >= iou_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class FaceDetector:
    """High-recall face detector with automatic local backend selection and offline fallbacks."""

    def __init__(
        self,
        score_threshold: float = FACE_SCORE_THRESHOLD,
        device: str | None = None,
        models_path: Path | None = None,
        backend: str = "auto",
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.device = device or get_device()
        self.models_path = Path(models_path) if models_path else models_dir()
        self.backend_name: str = "none"

        self._yunet: Any = None
        self._yunet_size: tuple[int, int] | None = None
        self._mtcnn: Any = None
        self._dnn: Any = None
        self._cascades: list[Any] = []

        self._init_backend(backend)

    def _init_backend(self, backend: str) -> None:
        order = (
            ["yunet", "mtcnn", "dnn", "haar"]
            if backend == "auto"
            else [backend]
        )
        for name in order:
            if name == "yunet" and self._try_init_yunet():
                self.backend_name = "yunet"
                return
            if name == "mtcnn" and self._try_init_mtcnn():
                self.backend_name = "mtcnn"
                return
            if name == "dnn" and self._try_init_dnn():
                self.backend_name = "opencv_dnn"
                return
            if name == "haar" and self._try_init_haar():
                self.backend_name = "opencv_haar"
                return
        logger.warning(
            "No neural/cascade face detector backend could be initialized; "
            "using structural OpenCV fallback."
        )
        self.backend_name = "fallback"

    def _try_init_yunet(self) -> bool:
        if not hasattr(cv2, "FaceDetectorYN"):
            return False
        onnx_path = self.models_path / YUNET_FILENAME
        if not onnx_path.is_file() and os.getenv("VIDEO_AUTO_DOWNLOAD_YUNET", "0").strip() in {"1", "true", "yes"}:
            try:
                import urllib.request

                self.models_path.mkdir(parents=True, exist_ok=True)
                tmp_path = onnx_path.with_suffix(".onnx.part")
                url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
                logger.info("Pobieranie szybkiego detektora twarzy YuNet (MIT) -> %s", onnx_path)
                req = urllib.request.Request(url, headers={"User-Agent": "ReportersWatch/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_path, "wb") as out:
                    out.write(resp.read())
                tmp_path.replace(onnx_path)
            except Exception as exc:
                logger.warning("Nie udało się pobrać YuNet (%s); używam kolejnego detektora.", exc)
        if not onnx_path.is_file():
            return False
        try:
            backend_id = cv2.dnn.DNN_BACKEND_OPENCV
            target_id = cv2.dnn.DNN_TARGET_CPU
            if self.device == "cuda" and hasattr(cv2.dnn, "DNN_BACKEND_CUDA"):
                try:
                    if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                        backend_id = cv2.dnn.DNN_BACKEND_CUDA
                        target_id = cv2.dnn.DNN_TARGET_CUDA
                except Exception:
                    pass
            self._yunet = cv2.FaceDetectorYN.create(
                str(onnx_path),
                "",
                (320, 320),
                score_threshold=self.score_threshold,
                nms_threshold=0.3,
                top_k=5000,
                backend_id=backend_id,
                target_id=target_id,
            )
            self._yunet_size = (320, 320)
            logger.info("Initialized OpenCV YuNet face detector from %s", onnx_path)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize YuNet (%s): %s", onnx_path, exc)
            self._yunet = None
            return False

    def _try_init_mtcnn(self) -> bool:
        try:
            import torch  # type: ignore
            from facenet_pytorch import MTCNN  # type: ignore

            torch_device = torch.device("cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu")
            # Lower P/R/O thresholds for high recall (NF-01, frontal/profile/occluded);
            # final filtering uses self.score_threshold (0.3).
            self._mtcnn = MTCNN(
                keep_all=True,
                min_face_size=20,
                thresholds=[0.45, 0.55, max(0.3, min(0.55, self.score_threshold))],
                factor=0.709,
                post_process=False,
                device=torch_device,
            )
            logger.info("Initialized facenet-pytorch MTCNN face detector on %s", torch_device)
            return True
        except Exception as exc:
            logger.debug("MTCNN unavailable: %s", exc)
            self._mtcnn = None
            return False

    def _try_init_dnn(self) -> bool:
        proto = self.models_path / DNN_PROTO_FILENAME
        weights = self.models_path / DNN_WEIGHTS_FILENAME
        if not (proto.is_file() and weights.is_file()):
            return False
        try:
            self._dnn = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
            logger.info("Initialized OpenCV DNN face detector from %s", weights)
            return True
        except Exception as exc:
            logger.warning("Failed to initialize OpenCV DNN face detector: %s", exc)
            self._dnn = None
            return False

    def _try_init_haar(self) -> bool:
        if not hasattr(cv2, "CascadeClassifier"):
            return False
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if not data_dir or not os.path.isdir(data_dir):
            return False
        names = [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ]
        loaded = []
        for fn in names:
            p = os.path.join(data_dir, fn)
            if os.path.isfile(p):
                c = cv2.CascadeClassifier(p)
                if not c.empty():
                    loaded.append((fn, c))
        if not loaded:
            return False
        self._cascades = loaded
        logger.info("Initialized OpenCV Haar face detector (%d cascades)", len(loaded))
        return True

    # -- inference ---------------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """Detect faces in a BGR uint8 frame and return boxes with score >= score_threshold."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        fh, fw = frame_bgr.shape[:2]
        if fh < 16 or fw < 16:
            return []

        if self._yunet is not None:
            dets = self._detect_yunet(frame_bgr)
        elif self._mtcnn is not None:
            dets = self._detect_mtcnn(frame_bgr)
        elif self._dnn is not None:
            dets = self._detect_dnn(frame_bgr)
        elif self._cascades:
            dets = self._detect_haar(frame_bgr)
        else:
            dets = []

        # Clip to frame and filter by score
        out: list[FaceDetection] = []
        for d in dets:
            if d.score < self.score_threshold:
                continue
            x0 = max(0.0, min(float(fw), d.x))
            y0 = max(0.0, min(float(fh), d.y))
            x1 = max(0.0, min(float(fw), d.x + d.w))
            y1 = max(0.0, min(float(fh), d.y + d.h))
            w, h = x1 - x0, y1 - y0
            if w >= 8.0 and h >= 8.0:
                out.append(FaceDetection(x0, y0, w, h, float(d.score), d.landmarks))
        return _nms_faces(out, iou_thresh=0.45)

    def _detect_yunet(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        fh, fw = frame_bgr.shape[:2]
        if self._yunet_size != (fw, fh):
            self._yunet.setInputSize((fw, fh))
            self._yunet_size = (fw, fh)
        _, raw = self._yunet.detect(frame_bgr)
        if raw is None or len(raw) == 0:
            return []
        out: list[FaceDetection] = []
        for row in raw:
            x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14]) if len(row) >= 15 else 1.0
            lm = [(float(row[i]), float(row[i + 1])) for i in range(4, 14, 2)] if len(row) >= 14 else None
            out.append(FaceDetection(x, y, w, h, score, lm))
        return out

    def _detect_mtcnn(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        from PIL import Image  # type: ignore

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        boxes, probs, landmarks = self._mtcnn.detect(img, landmarks=True)
        if boxes is None or probs is None:
            return []
        out: list[FaceDetection] = []
        for idx, (box, prob) in enumerate(zip(boxes, probs)):
            if prob is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            lm = None
            if landmarks is not None and landmarks[idx] is not None:
                lm = [(float(p[0]), float(p[1])) for p in landmarks[idx]]
            out.append(FaceDetection(x1, y1, x2 - x1, y2 - y1, float(prob), lm))
        return out

    def _detect_dnn(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        fh, fw = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self._dnn.setInput(blob)
        res = self._dnn.forward()
        out: list[FaceDetection] = []
        for i in range(res.shape[2]):
            score = float(res[0, 0, i, 2])
            if score < self.score_threshold:
                continue
            x1, y1, x2, y2 = res[0, 0, i, 3:7] * np.array([fw, fh, fw, fh])
            out.append(FaceDetection(float(x1), float(y1), float(x2 - x1), float(y2 - y1), score))
        return out

    def _detect_haar(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        fw = frame_bgr.shape[1]
        out: list[FaceDetection] = []
        for fn, cascade in self._cascades:
            rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
            for x, y, w, h in rects:
                out.append(FaceDetection(float(x), float(y), float(w), float(h), 0.75))
            if "profile" in fn:
                flipped = cv2.flip(gray, 1)
                frects = cascade.detectMultiScale(
                    flipped, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24)
                )
                for x, y, w, h in frects:
                    out.append(FaceDetection(float(fw - x - w), float(y), float(w), float(h), 0.7))
        return out
