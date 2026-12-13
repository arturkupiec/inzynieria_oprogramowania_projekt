"""512-dim face embedding extractor for reporter recognition (WF-11, NF-07).

Uses ``facenet-pytorch`` ``InceptionResnetV1`` (MIT license) loaded strictly from local weights
in ``VIDEO_MODELS_DIR`` (no implicit cloud downloads on-premise). When local neural weights have
not been downloaded yet, falls back to a deterministic 512-dim L2-normalized local facial
structure descriptor so offline/dev pipelines and unit tests work seamlessly.

Cosine similarity threshold (PDF 7.3): ``>= 0.5`` -> reporter (do not mask); ``< 0.5`` -> mask.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from shared.config import get_device
from video_worker.settings import EMBEDDING_DIM, REPORTER_COSINE_THRESHOLD, models_dir

logger = logging.getLogger(__name__)

INCEPTION_WEIGHTS_FILENAME = "20180402-114759-vggface2.pt"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def cosine_similarity(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    va = l2_normalize(np.asarray(a, dtype=np.float32))
    vb = l2_normalize(np.asarray(b, dtype=np.float32))
    if va.shape != vb.shape or va.size == 0:
        return -1.0
    sim = float(np.dot(va, vb))
    return float(np.clip(sim, -1.0, 1.0))


def max_cosine_similarity(
    embedding: Sequence[float] | np.ndarray,
    references: Sequence[Sequence[float] | np.ndarray] | None,
) -> float:
    if not references:
        return -1.0
    return max(cosine_similarity(embedding, ref) for ref in references)


def is_reporter_match(
    embedding: Sequence[float] | np.ndarray,
    reporter_embeddings: Sequence[Sequence[float] | np.ndarray] | None,
    threshold: float = REPORTER_COSINE_THRESHOLD,
) -> bool:
    """Return True iff cosine similarity against any reporter reference is >= threshold (0.5)."""
    if not reporter_embeddings:
        return False
    return max_cosine_similarity(embedding, reporter_embeddings) >= float(threshold)


def _find_local_inception_weights(models_path: Path) -> Path | None:
    candidates = [
        models_path / INCEPTION_WEIGHTS_FILENAME,
        models_path / "vggface2_inception_resnet_v1.pt",
        Path.home() / ".cache" / "torch" / "checkpoints" / INCEPTION_WEIGHTS_FILENAME,
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    return None


def _deterministic_512_descriptor(face_bgr: np.ndarray) -> np.ndarray:
    """Deterministic 512-dim L2-normalized facial structure descriptor (offline fallback).

    Focuses on fine/mid-scale facial landmark structure (signed Sobel gradients, Laplacian
    detail, and mid-frequency 2D DCT inside the central face crop) so it strongly discriminates
    between identities while producing ~0 similarity against pixelated+noisy masks (NF-07).
    """
    if face_bgr.ndim == 2:
        face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_GRAY2BGR)
    resized = cv2.resize(face_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    # Focus on inner face region (margins 10%..90%) to avoid background silhouette bias
    inner = resized[12:116, 12:116]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = gray - float(gray.mean())
    gstd = float(gray.std())
    if gstd > 1e-6:
        gray = gray / gstd

    # 1. Signed Sobel gradients pooled on 12x12 cells (dx & dy -> 2 * 144 = 288 dims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx12 = cv2.resize(gx, (12, 12), interpolation=cv2.INTER_AREA).reshape(-1)
    gy12 = cv2.resize(gy, (12, 12), interpolation=cv2.INTER_AREA).reshape(-1)
    part_grad = l2_normalize(np.concatenate([gx12, gy12]))  # 288

    # 2. Signed Laplacian fine facial detail on 10x10 grid (100 dims)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    part_lap = l2_normalize(cv2.resize(lap, (10, 10), interpolation=cv2.INTER_AREA).reshape(-1))  # 100

    # 3. Mid-frequency 2D DCT of 64x64 inner face (frequencies 2..12 -> 10x10 = 100 dims)
    gray64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    dct_full = cv2.dct(gray64)
    part_dct = l2_normalize(dct_full[2:12, 2:12].reshape(-1))  # 100

    # 4. High-pass chroma contrast on 4x3 grids for a* and b* (2 * 12 = 24 dims)
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_hp = lab[:, :, 1] - cv2.boxFilter(lab[:, :, 1], -1, (15, 15))
    b_hp = lab[:, :, 2] - cv2.boxFilter(lab[:, :, 2], -1, (15, 15))
    a_grid = cv2.resize(a_hp, (4, 3), interpolation=cv2.INTER_AREA).reshape(-1)
    b_grid = cv2.resize(b_hp, (4, 3), interpolation=cv2.INTER_AREA).reshape(-1)
    part_chroma = l2_normalize(np.concatenate([a_grid, b_grid]))  # 24

    feat = np.concatenate(
        [
            0.45 * part_grad,
            0.25 * part_lap,
            0.25 * part_dct,
            0.05 * part_chroma,
        ]
    ).astype(np.float32)
    assert feat.shape == (EMBEDDING_DIM,)
    return l2_normalize(feat)


class FaceEmbedder:
    """512-dim face embedder using local ``facenet-pytorch`` InceptionResnetV1 or deterministic fallback."""

    def __init__(
        self,
        device: str | None = None,
        models_path: Path | None = None,
        backend: str = "auto",
    ) -> None:
        self.device = device or get_device()
        self.models_path = Path(models_path) if models_path else models_dir()
        self.backend_name = "fallback_512"
        self._model: Any = None
        self._torch: Any = None
        self._torch_device: Any = None

        if backend in ("auto", "facenet"):
            self._try_init_facenet()

    def _try_init_facenet(self) -> bool:
        weights = _find_local_inception_weights(self.models_path)
        if weights is None:
            logger.info(
                "Local InceptionResnetV1 weights not found in %s; using deterministic 512-dim fallback.",
                self.models_path,
            )
            return False
        try:
            import torch  # type: ignore
            from facenet_pytorch import InceptionResnetV1  # type: ignore

            torch_device = torch.device(
                "cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu"
            )
            model = InceptionResnetV1(pretrained=None, classify=False)
            state = torch.load(str(weights), map_location="cpu", weights_only=False)
            # Filter out classification head weights if present in VGGFace2 checkpoint
            model_dict = model.state_dict()
            filtered = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}
            model.load_state_dict(filtered, strict=False)
            model.eval().to(torch_device)
            self._model = model
            self._torch = torch
            self._torch_device = torch_device
            self.backend_name = "facenet_inception_resnet_v1"
            logger.info("Loaded InceptionResnetV1 weights from %s on %s", weights, torch_device)
            return True
        except Exception as exc:
            logger.warning("Failed to load InceptionResnetV1 (%s): %s; using fallback.", weights, exc)
            self._model = None
            return False

    def extract(self, face_bgr: np.ndarray) -> list[float]:
        """Compute a 512-dim L2-normalized embedding from a BGR face crop."""
        if face_bgr is None or face_bgr.size == 0:
            return [0.0] * EMBEDDING_DIM
        if self._model is not None and self._torch is not None:
            return self._extract_facenet(face_bgr)
        return _deterministic_512_descriptor(face_bgr).tolist()

    def _extract_facenet(self, face_bgr: np.ndarray) -> list[float]:
        if face_bgr.ndim == 2:
            face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)
        arr = (rgb.astype(np.float32) - 127.5) / 128.0
        tensor = self._torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self._torch_device)
        with self._torch.no_grad():
            emb = self._model(tensor).squeeze(0).detach().cpu().numpy()
        return l2_normalize(emb).tolist()

    def extract_from_box(
        self, frame_bgr: np.ndarray, box: tuple[float, float, float, float]
    ) -> list[float]:
        """Crop ``(x, y, w, h)`` from ``frame_bgr`` and return its 512-dim embedding."""
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = box
        x0 = max(0, int(np.floor(x)))
        y0 = max(0, int(np.floor(y)))
        x1 = min(fw, int(np.ceil(x + w)))
        y1 = min(fh, int(np.ceil(y + h)))
        if x1 <= x0 or y1 <= y0:
            return [0.0] * EMBEDDING_DIM
        return self.extract(frame_bgr[y0:y1, x0:x1])
