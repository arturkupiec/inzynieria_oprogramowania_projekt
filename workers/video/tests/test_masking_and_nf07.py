"""Tests for irreversible masking (WF-15, NF-07), margins (+15%/+25%), and zero Gaussian blur."""

from __future__ import annotations

import inspect

import cv2
import numpy as np
import pytest

from video_worker import masking
from video_worker.detectors.embeddings import (
    FaceEmbedder,
    cosine_similarity,
    is_reporter_match,
    max_cosine_similarity,
)
from video_worker.masking import (
    SOLID_FILL_BGR,
    Box,
    apply_mask,
    expand_box,
    pixelate_block_size,
    pixelate_with_noise,
    solid_fill,
)
from video_worker.settings import MASK_MARGIN_PCT_FILE, MASK_MARGIN_PCT_LIVE


def _draw_synthetic_face(seed: int, size: int = 160) -> np.ndarray:
    """Draw a rich, distinct synthetic face-like portrait (skin, eyes, eyebrows, nose, mouth, hair)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    bg = rng.integers(20, 90, size=3, dtype=np.uint8)
    img[:] = bg

    skin = np.array(
        [
            int(rng.integers(120, 185)),
            int(rng.integers(155, 215)),
            int(rng.integers(185, 240)),
        ],
        dtype=np.uint8,
    )
    cx, cy = size // 2 + int(rng.integers(-6, 7)), size // 2 + int(rng.integers(-4, 5))
    rx, ry = int(size * rng.uniform(0.30, 0.36)), int(size * rng.uniform(0.36, 0.43))
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, skin.tolist(), -1)

    # Hair band at top
    hair = rng.integers(15, 110, size=3).tolist()
    cv2.ellipse(img, (cx, cy - int(ry * 0.55)), (rx, int(ry * 0.45)), 0, 180, 360, hair, -1)

    # Eyes & eyebrows
    eye_dx = int(rx * rng.uniform(0.35, 0.48))
    eye_y = cy - int(ry * rng.uniform(0.12, 0.24))
    eye_r = max(4, int(size * rng.uniform(0.04, 0.065)))
    iris = rng.integers(10, 90, size=3).tolist()
    for sx in (-1, 1):
        ex = cx + sx * eye_dx
        cv2.circle(img, (ex, eye_y), eye_r + 2, (240, 240, 240), -1)
        cv2.circle(img, (ex, eye_y), eye_r, iris, -1)
        cv2.line(img, (ex - eye_r - 4, eye_y - eye_r - 5), (ex + eye_r + 4, eye_y - eye_r - 7), hair, 3)

    # Nose
    nose_y = cy + int(ry * 0.08)
    nose_col = np.clip(skin.astype(int) - 35, 0, 255).tolist()
    pts = np.array([[cx, eye_y + 6], [cx - 8, nose_y], [cx + 8, nose_y]], dtype=np.int32)
    cv2.fillPoly(img, [pts], nose_col)

    # Mouth
    mouth_y = cy + int(ry * rng.uniform(0.36, 0.48))
    mouth_w = int(rx * rng.uniform(0.28, 0.44))
    lip_col = [int(rng.integers(60, 110)), int(rng.integers(50, 95)), int(rng.integers(140, 210))]
    cv2.ellipse(img, (cx, mouth_y), (mouth_w, max(4, int(size * 0.045))), 0, 0, 360, lip_col, -1)

    # Cheek shading / glasses variation for strong inter-person uniqueness
    if seed % 2 == 0:
        cv2.rectangle(img, (cx - eye_dx - 14, eye_y - 11), (cx - eye_dx + 14, eye_y + 11), (30, 30, 30), 2)
        cv2.rectangle(img, (cx + eye_dx - 14, eye_y - 11), (cx + eye_dx + 14, eye_y + 11), (30, 30, 30), 2)
    if seed % 3 == 0:
        # Beard / chin shadow
        cv2.ellipse(img, (cx, cy + int(ry * 0.65)), (int(rx * 0.72), int(ry * 0.35)), 0, 0, 180, hair, -1)
    return img


def test_no_gaussian_blur_anywhere_in_masking_module() -> None:
    """WF-15: Gaussian blur MUST NOT be used in masking."""
    src = inspect.getsource(masking)
    assert "GaussianBlur" not in src
    assert "gaussian" not in src.lower().replace("no gaussian blur", "")


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (32, 16),
        (64, 16),
        (127, 16),
        (128, 16),
        (136, 17),
        (256, 32),
        (400, 50),
    ],
)
def test_pixelate_block_size_formula(width: int, expected: int) -> None:
    assert pixelate_block_size(width) == expected


def test_pixelate_with_noise_is_stochastic_and_destroys_detail() -> None:
    face = _draw_synthetic_face(seed=7, size=192)
    a = face.copy()
    b = face.copy()
    box = Box(0, 0, 192, 192)

    pixelate_with_noise(a, box, rng=np.random.default_rng(1))
    pixelate_with_noise(b, box, rng=np.random.default_rng(2))

    # Must not equal original and two independent maskings must differ due to random uint8 noise
    assert not np.array_equal(a, face)
    assert not np.array_equal(a, b)
    # High mean absolute difference against original
    assert float(np.mean(np.abs(a.astype(np.int16) - face.astype(np.int16)))) > 12.0


def test_solid_fill_for_plates_and_text() -> None:
    frame = np.full((200, 300, 3), 230, dtype=np.uint8)
    apply_mask(frame, "plate", (20, 30, 100, 30))
    apply_mask(frame, "text", (150, 100, 80, 25))

    plate_roi = frame[30:60, 20:120]
    text_roi = frame[100:125, 150:230]
    assert np.all(plate_roi == np.array(SOLID_FILL_BGR, dtype=np.uint8))
    assert np.all(text_roi == np.array(SOLID_FILL_BGR, dtype=np.uint8))
    # Outside regions untouched
    assert int(frame[0, 0, 0]) == 230


def test_expand_box_margins_15_and_25_percent_and_clipping() -> None:
    # +15% on 100x80 box at (100, 100) inside 640x480 -> margin_x=15, margin_y=12
    b15 = expand_box(100, 100, 100, 80, MASK_MARGIN_PCT_FILE, 640, 480)
    assert b15 == Box(85, 88, 130, 104)

    # +25% on 100x80 box at (100, 100) inside 640x480 -> margin_x=25, margin_y=20
    b25 = expand_box(100, 100, 100, 80, MASK_MARGIN_PCT_LIVE, 640, 480)
    assert b25 == Box(75, 80, 150, 120)

    # Edge clipping near (0, 0) and (640, 480)
    clipped = expand_box(5, 5, 100, 100, MASK_MARGIN_PCT_LIVE, 640, 480)
    assert clipped.x == 0 and clipped.y == 0
    assert clipped.x + clipped.w <= 640 and clipped.y + clipped.h <= 480


def test_nf07_zero_embedding_matches_on_masked_faces() -> None:
    """NF-07 / T-11: 0 matches of face recognition on masked areas across 20 faces."""
    embedder = FaceEmbedder(backend="fallback")

    matches = 0
    for seed in range(1, 21):
        orig = _draw_synthetic_face(seed=seed, size=160)
        emb_orig = embedder.extract(orig)
        assert len(emb_orig) == 512

        # Slight brightness jitter of the SAME unmasked face MUST match (>= 0.5)
        jittered = np.clip(orig.astype(np.int16) + 8, 0, 255).astype(np.uint8)
        emb_same = embedder.extract(jittered)
        assert cosine_similarity(emb_orig, emb_same) >= 0.85
        assert is_reporter_match(emb_same, [emb_orig], threshold=0.5) is True

        # Masked face (pixelation block >= 16 + random noise) MUST NOT match (< 0.5)
        masked = orig.copy()
        pixelate_with_noise(masked, Box(0, 0, 160, 160), rng=np.random.default_rng(100 + seed))
        emb_masked = embedder.extract(masked)
        sim_masked = max_cosine_similarity(emb_masked, [emb_orig])
        if sim_masked >= 0.5:
            matches += 1

    assert matches == 0, f"NF-07 violated: {matches} masked faces matched >= 0.5!"
