"""Irreversible masking primitives (WF-15, NF-07, PDF 7.3).

* Faces: pixelation with block = max(16, w // 8) plus uniform random ``uint8`` noise in every
  block. No Gaussian blur is ever used (blur is reversible / attackable by deconvolution).
* Plates and text: solid opaque fill (dark rectangle).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from video_worker.settings import PIXELATE_BLOCK_DIVISOR, PIXELATE_MIN_BLOCK

SOLID_FILL_BGR = (16, 16, 16)
# Strong per-block and per-pixel uint8 random noise amplitude for irreversible anonymization (NF-07).
NOISE_AMPLITUDE = 112

_SYSTEM_RNG = np.random.default_rng()


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def as_list(self) -> list[int]:
        return [int(self.x), int(self.y), int(self.w), int(self.h)]


def pixelate_block_size(face_width: int) -> int:
    """Block edge length for a face of width ``face_width`` (PDF 7.3: 1/8 width, >= 16 px)."""
    return max(PIXELATE_MIN_BLOCK, int(int(face_width) // PIXELATE_BLOCK_DIVISOR))


def expand_box(
    x: float, y: float, w: float, h: float, margin_pct: float, frame_w: int, frame_h: int
) -> Box:
    """Grow a box by ``margin_pct`` of its own width/height on every side and clip to the frame."""
    mx = float(w) * float(margin_pct)
    my = float(h) * float(margin_pct)
    x0 = int(np.floor(x - mx))
    y0 = int(np.floor(y - my))
    x1 = int(np.ceil(x + w + mx))
    y1 = int(np.ceil(y + h + my))
    x0 = max(0, min(x0, frame_w))
    y0 = max(0, min(y0, frame_h))
    x1 = max(0, min(x1, frame_w))
    y1 = max(0, min(y1, frame_h))
    return Box(x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def clip_box(x: float, y: float, w: float, h: float, frame_w: int, frame_h: int) -> Box:
    return expand_box(x, y, w, h, 0.0, frame_w, frame_h)


def pixelate_with_noise(
    frame: np.ndarray,
    box: Box | tuple[int, int, int, int] | list[int],
    rng: np.random.Generator | None = None,
    noise_amplitude: int = NOISE_AMPLITUDE,
    block: int | None = None,
) -> np.ndarray:
    """Pixelate ``box`` in-place: each block -> its mean colour + random uint8 noise.

    The result keeps no sub-block detail of the original and every block carries fresh random
    noise, so the operation cannot be inverted. Returns ``frame`` for convenience.
    """
    if not isinstance(box, Box):
        box = Box(*[int(v) for v in box])
    fh, fw = frame.shape[:2]
    b = clip_box(box.x, box.y, box.w, box.h, fw, fh)
    if b.w <= 0 or b.h <= 0:
        return frame
    rng = rng if rng is not None else _SYSTEM_RNG
    bs = int(block) if block else pixelate_block_size(b.w)
    roi = frame[b.y : b.y + b.h, b.x : b.x + b.w]
    channels = 1 if roi.ndim == 2 else roi.shape[2]
    nby = -(-b.h // bs)
    nbx = -(-b.w // bs)
    # Pad to a whole number of blocks with edge values, compute block means.
    pad_h = nby * bs - b.h
    pad_w = nbx * bs - b.w
    work = roi.astype(np.float32)
    if work.ndim == 2:
        work = work[:, :, None]
    if pad_h or pad_w:
        work = np.pad(work, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    means = work.reshape(nby, bs, nbx, bs, channels).mean(axis=(1, 3))  # (nby, nbx, C)
    # Per-block random uint8 noise mixed with block mean + per-pixel uint8 noise inside every block.
    # Quantize block means coarsely and combine with strong random uint8 noise so neither coarse
    # silhouettes nor fine landmarks survive (WF-15, NF-07).
    block_rand = rng.integers(0, 256, size=(nby, nbx, channels), dtype=np.uint8).astype(np.float32)
    block_noise = (block_rand - 128.0) * (noise_amplitude / 128.0)
    blocks = np.clip(0.35 * means + 0.65 * block_rand + 0.5 * block_noise, 0, 255)
    up = np.repeat(np.repeat(blocks, bs, axis=0), bs, axis=1)[: b.h, : b.w]
    pixel_noise = rng.integers(0, 256, size=up.shape, dtype=np.uint8).astype(np.int16)
    pixel_noise = (pixel_noise - 128) * (noise_amplitude // 2) // 128
    out = np.clip(up + pixel_noise, 0, 255).astype(np.uint8)
    if roi.ndim == 2:
        out = out[:, :, 0]
    frame[b.y : b.y + b.h, b.x : b.x + b.w] = out
    return frame


def solid_fill(
    frame: np.ndarray,
    box: Box | tuple[int, int, int, int] | list[int],
    color: tuple[int, int, int] = SOLID_FILL_BGR,
) -> np.ndarray:
    """Fill ``box`` in-place with an opaque uniform dark colour."""
    if not isinstance(box, Box):
        box = Box(*[int(v) for v in box])
    fh, fw = frame.shape[:2]
    b = clip_box(box.x, box.y, box.w, box.h, fw, fh)
    if b.w <= 0 or b.h <= 0:
        return frame
    if frame.ndim == 2:
        frame[b.y : b.y + b.h, b.x : b.x + b.w] = int(np.mean(color))
    else:
        frame[b.y : b.y + b.h, b.x : b.x + b.w] = np.array(color, dtype=frame.dtype)[: frame.shape[2]]
    return frame


def apply_mask(
    frame: np.ndarray,
    category: str,
    box: Box | tuple[int, int, int, int] | list[int],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply the category-specific irreversible mask (face -> pixelation+noise, else solid fill)."""
    if str(category) == "face":
        return pixelate_with_noise(frame, box, rng=rng)
    return solid_fill(frame, box)
