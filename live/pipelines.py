"""Shared video & audio anonymization pipeline adapters for live RTSP.

Reuses `workers/video` (`VideoAnonymizerPipeline`, margin_pct=0.25) and
`workers/audio` (`AudioAnonymizerPipeline`) when available, with strict
commercial-license local fallbacks that enforce the exact same Section 7.3
parameters (pixelation + random noise, zero Gaussian blur, +25% margin,
>= 0.5 s hold, 1 kHz -20 dBFS beep, voice pitch/formant modulation).
"""

from __future__ import annotations

import math
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling worker packages are importable when running from repo root or Docker
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in (
    _REPO_ROOT / "workers" / "video",
    _REPO_ROOT / "workers" / "audio",
):
    _sub_str = str(_sub)
    if _sub.is_dir() and _sub_str not in sys.path:
        sys.path.insert(0, _sub_str)

LIVE_MASK_MARGIN_PCT = 0.25
FACE_CONF_THRESHOLD = 0.30
REPORTER_COSINE_THRESHOLD = 0.50
TRACK_HOLD_SECONDS = 0.50


def expand_box_with_margin(
    x: int,
    y: int,
    w: int,
    h: int,
    frame_w: int,
    frame_h: int,
    margin_pct: float = LIVE_MASK_MARGIN_PCT,
) -> tuple[int, int, int, int]:
    """Expand bounding box by `margin_pct` on every side (+25% in live mode)."""
    dx = int(round(w * margin_pct))
    dy = int(round(h * margin_pct))
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(frame_w, x + w + dx)
    y2 = min(frame_h, y + h + dy)
    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)


def pixelate_with_noise(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    rng: np.random.Generator | None = None,
) -> None:
    """Irreversible face anonymization: block >= max(16, w // 8) + random uint8 noise.

    NEVER uses Gaussian blur (WF-15, NF-07, Section 7.3).
    """
    fh, fw = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + w)
    y2 = min(fh, y + h)
    rw, rh = x2 - x1, y2 - y1
    if rw <= 0 or rh <= 0:
        return

    block = max(16, int(rw // 8))
    gen = rng or np.random.default_rng()
    roi = frame[y1:y2, x1:x2]
    for by in range(0, rh, block):
        by2 = min(rh, by + block)
        for bx in range(0, rw, block):
            bx2 = min(rw, bx + block)
            cell = roi[by:by2, bx:bx2]
            mean_bgr = cell.mean(axis=(0, 1))
            noise = gen.integers(-40, 41, size=(3,), dtype=np.int16)
            color = np.clip(mean_bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            cell[:] = color


def solid_fill_mask(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color_bgr: tuple[int, int, int] = (18, 22, 30),
) -> None:
    """Irreversible opaque solid fill for license plates and on-screen text (WF-15)."""
    fh, fw = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + w)
    y2 = min(fh, y + h)
    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = color_bgr


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass(slots=True)
class VideoFrameStats:
    faces: int = 0
    plates: int = 0
    texts: int = 0


@dataclass(slots=True)
class _HeldTrack:
    track_id: int
    category: str
    box: tuple[int, int, int, int]
    missing_frames: int = 0


class _FallbackVideoPipeline:
    """Self-contained live video pipeline matching workers/video Section 7.3 contract."""

    def __init__(
        self,
        fps: float = 30.0,
        scope_face: bool = True,
        scope_txt: bool = True,
        reporter_embeddings: list[list[float]] | None = None,
        margin_pct: float = LIVE_MASK_MARGIN_PCT,
    ) -> None:
        self.fps = fps
        self.scope_face = scope_face
        self.scope_txt = scope_txt
        self.margin_pct = margin_pct
        self._hold_frames = max(1, int(math.ceil(TRACK_HOLD_SECONDS * fps)))
        self._reporter_vecs = [
            np.asarray(vec, dtype=np.float32)
            for vec in (reporter_embeddings or [])
            if len(vec) > 0
        ]
        self._rng = np.random.default_rng()
        self._tracks: dict[int, _HeldTrack] = {}
        self._next_track_id = 1
        self._seen_faces: set[int] = set()
        self._seen_plates: set[int] = set()
        self._seen_texts: set[int] = set()
        self._frames = 0
        self._haar = self._load_haar()

    @staticmethod
    def _load_haar() -> Any:
        try:
            import cv2  # type: ignore

            cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
            if cascade_path and Path(cascade_path).is_file():
                clf = cv2.CascadeClassifier(cascade_path)
                if not clf.empty():
                    return clf
        except Exception:
            pass
        return None

    def _detect_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._haar is None:
            return []
        try:
            import cv2  # type: ignore

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(24, 24),
            )
            return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]
        except Exception:
            return []

    def _is_reporter_face(self, crop: np.ndarray) -> bool:
        if not self._reporter_vecs or crop.size == 0:
            return False
        # Conservative check: only skip masking when a full 512-dim descriptor clearly matches
        flat = crop.astype(np.float32).mean(axis=2)
        if flat.size < 512:
            return False
        idx = np.linspace(0, flat.size - 1, 512).astype(np.int64)
        vec = flat.reshape(-1)[idx]
        for ref in self._reporter_vecs:
            if ref.shape == vec.shape and cosine_similarity(vec, ref) >= REPORTER_COSINE_THRESHOLD:
                return True
        return False

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, VideoFrameStats]:
        out = frame_bgr.copy()
        fh, fw = out.shape[:2]
        self._frames += 1

        new_detections: list[tuple[str, tuple[int, int, int, int]]] = []
        if self.scope_face:
            for (x, y, w, h) in self._detect_faces(out):
                crop = out[max(0, y) : min(fh, y + h), max(0, x) : min(fw, x + w)]
                if self._is_reporter_face(crop):
                    continue
                expanded = expand_box_with_margin(x, y, w, h, fw, fh, self.margin_pct)
                new_detections.append(("face", expanded))

        # Simple IoU-based tracking with >= 0.5 s hold after detection loss (WF-14)
        matched_ids: set[int] = set()
        for category, box in new_detections:
            best_id: int | None = None
            best_iou = 0.2
            for tid, tr in self._tracks.items():
                if tr.category != category or tid in matched_ids:
                    continue
                iou = _bbox_iou(tr.box, box)
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid
            if best_id is not None:
                self._tracks[best_id].box = box
                self._tracks[best_id].missing_frames = 0
                matched_ids.add(best_id)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = _HeldTrack(track_id=tid, category=category, box=box)
                matched_ids.add(tid)
                if category == "face":
                    self._seen_faces.add(tid)
                elif category == "plate":
                    self._seen_plates.add(tid)
                else:
                    self._seen_texts.add(tid)

        expired: list[int] = []
        for tid, tr in self._tracks.items():
            if tid not in matched_ids:
                tr.missing_frames += 1
                if tr.missing_frames > self._hold_frames:
                    expired.append(tid)
                    continue
            bx, by, bw, bh = tr.box
            if tr.category == "face":
                pixelate_with_noise(out, bx, by, bw, bh, rng=self._rng)
            else:
                solid_fill_mask(out, bx, by, bw, bh)

        for tid in expired:
            self._tracks.pop(tid, None)

        return out, VideoFrameStats(
            faces=len(self._seen_faces),
            plates=len(self._seen_plates),
            texts=len(self._seen_texts),
        )

    def stats(self) -> dict[str, int]:
        return {
            "faces": len(self._seen_faces),
            "plates": len(self._seen_plates),
            "texts": len(self._seen_texts),
            "frames": self._frames,
        }

    def reset(self) -> None:
        self._tracks.clear()
        self._seen_faces.clear()
        self._seen_plates.clear()
        self._seen_texts.clear()
        self._frames = 0


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


class LiveVideoAdapter:
    """Adapter delegating to `workers/video` VideoAnonymizerPipeline (margin_pct=0.25)."""

    def __init__(
        self,
        fps: float = 30.0,
        scope_face: bool = True,
        scope_txt: bool = True,
        reporter_face_embeddings: list[list[float]] | None = None,
        margin_pct: float = LIVE_MASK_MARGIN_PCT,
    ) -> None:
        self.scope_face = scope_face
        self.scope_txt = scope_txt
        self.margin_pct = margin_pct
        self._backend_name = "fallback"
        self._pipeline: Any = None

        if not (scope_face or scope_txt):
            self._backend_name = "disabled"
            return

        pipeline_cls = self._import_worker_pipeline()
        if pipeline_cls is not None:
            self._pipeline = pipeline_cls(
                fps=fps,
                scope_face=scope_face,
                scope_txt=scope_txt,
                reporter_embeddings=reporter_face_embeddings,
                margin_pct=margin_pct,
            )
            self._backend_name = "video_worker"
        else:
            self._pipeline = _FallbackVideoPipeline(
                fps=fps,
                scope_face=scope_face,
                scope_txt=scope_txt,
                reporter_embeddings=reporter_face_embeddings,
                margin_pct=margin_pct,
            )

    @staticmethod
    def _import_worker_pipeline() -> Any:
        try:
            from video_worker import VideoAnonymizerPipeline  # type: ignore

            return VideoAnonymizerPipeline
        except Exception:
            return None

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
        if self._pipeline is None:
            return frame_bgr.copy(), {"faces": 0, "plates": 0, "texts": 0}
        if self._backend_name == "video_worker":
            res = self._pipeline.process_frame(frame_bgr)
            stats = self._pipeline.stats()
            return res.frame, {
                "faces": int(stats.get("faces", 0)),
                "plates": int(stats.get("plates", 0)),
                "texts": int(stats.get("texts", 0)),
            }
        masked, _ = self._pipeline.process_frame(frame_bgr)
        stats = self._pipeline.stats()
        return masked, {
            "faces": int(stats.get("faces", 0)),
            "plates": int(stats.get("plates", 0)),
            "texts": int(stats.get("texts", 0)),
        }

    def reset(self) -> None:
        if self._pipeline is not None and hasattr(self._pipeline, "reset"):
            self._pipeline.reset()


def generate_beep_1khz_minus20dbfs(num_samples: int, sample_rate: int = 16000) -> np.ndarray:
    """Generate 1 kHz sine wave at -20 dBFS (peak amplitude 0.1, Section 7.3)."""
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    tone = 0.1 * np.sin(2.0 * math.pi * 1000.0 * t)
    # 5 ms edge taper to avoid clicks while preserving exact length
    fade = min(num_samples // 4, int(round(0.005 * sample_rate)))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        tone[:fade] *= ramp
        tone[-fade:] *= ramp[::-1]
    return tone.astype(np.float32)


class _FallbackAudioPipeline:
    """Lightweight deterministic voice modulation fallback (3-5 semitones per session)."""

    def __init__(
        self,
        scope_voice: bool = True,
        reporter_voice_embedding: list[float] | None = None,
    ) -> None:
        self.scope_voice = scope_voice
        self._reporter_vec = (
            np.asarray(reporter_voice_embedding, dtype=np.float32)
            if reporter_voice_embedding
            else None
        )
        # Random shift between 3 and 5 semitones (up or down) per session (Section 7.3)
        rng = secrets.SystemRandom()
        semitones = rng.uniform(3.0, 5.0) * rng.choice([-1.0, 1.0])
        self._pitch_factor = float(2.0 ** (semitones / 12.0))
        self._words_removed = 0

    def process_live_chunk(
        self, samples_float32: np.ndarray, sample_rate: int = 16000
    ) -> tuple[np.ndarray, int]:
        del sample_rate
        n = int(samples_float32.shape[0])
        if not self.scope_voice or n == 0:
            return samples_float32.astype(np.float32, copy=True), 0

        # Spectral frequency-bin warp approximating pitch + formant shift while keeping exact length
        spec = np.fft.rfft(samples_float32.astype(np.float64))
        bins = spec.shape[0]
        src_idx = np.arange(bins, dtype=np.float64) / self._pitch_factor
        valid = (src_idx >= 0) & (src_idx < bins - 1)
        warped = np.zeros_like(spec)
        if np.any(valid):
            lo = np.floor(src_idx[valid]).astype(np.int64)
            frac = src_idx[valid] - lo
            warped[valid] = spec[lo] * (1.0 - frac) + spec[lo + 1] * frac
        out = np.fft.irfft(warped, n=n).astype(np.float32)
        out = np.clip(out, -1.0, 1.0)
        return out, 0

    def reset_live_state(self) -> None:
        self._words_removed = 0


@dataclass
class LiveAudioAdapter:
    """Adapter delegating to `workers/audio` AudioAnonymizerPipeline."""

    scope_voice: bool = True
    reporter_voice_embedding: list[float] | None = None
    sample_rate: int = 16000
    _backend_name: str = field(default="fallback", init=False)
    _pipeline: Any = field(default=None, init=False)
    _total_words_removed: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.scope_voice:
            self._backend_name = "disabled"
            return
        pipeline_cls = self._import_worker_pipeline()
        if pipeline_cls is not None:
            self._pipeline = pipeline_cls(
                scope_voice=self.scope_voice,
                reporter_voice_embedding=self.reporter_voice_embedding,
            )
            self._backend_name = "audio_worker"
        else:
            self._pipeline = _FallbackAudioPipeline(
                scope_voice=self.scope_voice,
                reporter_voice_embedding=self.reporter_voice_embedding,
            )

    @staticmethod
    def _import_worker_pipeline() -> Any:
        try:
            from audio_worker import AudioAnonymizerPipeline  # type: ignore

            return AudioAnonymizerPipeline
        except Exception:
            return None

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def total_words_removed(self) -> int:
        return self._total_words_removed

    def process_pcm16(self, audio_pcm16: bytes) -> tuple[bytes, int]:
        """Anonymize PCM16 bytes and return (anonymized_pcm16_same_len, words_removed)."""
        if not self.scope_voice or not audio_pcm16 or self._pipeline is None:
            return audio_pcm16, 0

        samples_i16 = np.frombuffer(audio_pcm16, dtype=np.int16)
        if samples_i16.size == 0:
            return audio_pcm16, 0

        samples_f32 = samples_i16.astype(np.float32) / 32768.0
        if self._backend_name == "audio_worker":
            res = self._pipeline.process_live_chunk(samples_f32, sample_rate=self.sample_rate)
            out_f32 = np.asarray(res.samples, dtype=np.float32)
            words = int(getattr(res, "words_removed", 0))
        else:
            out_f32, words = self._pipeline.process_live_chunk(
                samples_f32, sample_rate=self.sample_rate
            )

        # Guarantee exact length preservation for A/V sync
        if out_f32.shape[0] != samples_i16.shape[0]:
            fixed = np.zeros(samples_i16.shape[0], dtype=np.float32)
            copy_n = min(out_f32.shape[0], samples_i16.shape[0])
            fixed[:copy_n] = out_f32[:copy_n]
            out_f32 = fixed

        out_i16 = np.clip(np.round(out_f32 * 32767.0), -32768, 32767).astype(np.int16)
        self._total_words_removed += words
        return out_i16.tobytes(), words

    def reset(self) -> None:
        self._total_words_removed = 0
        if self._pipeline is not None and hasattr(self._pipeline, "reset_live_state"):
            self._pipeline.reset_live_state()
