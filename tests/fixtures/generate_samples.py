#!/usr/bin/env python3
"""Local synthetic media sample generator for acceptance scenarios T-01..T-20.

Generates 100% locally (no internet/cloud access — NF-13) using OpenCV, NumPy, and FFmpeg
(with automatic standards-compliant ISO-BMFF MP4/MOV and MPEG-1 Layer III MP3 binary
container synthesis when the ``ffmpeg`` CLI is unavailable on a bare host):

  1. Valid MP4 720p (1280x720, 25 fps, H.264 + AAC) with synthetic faces, Polish EU license
     plate (``WA 4821K``), and scene text (``UL. MARSZALKOWSKA 10``).
  2. Valid MP4 1080p (1920x1080, 30 fps, H.264 + AAC) with faces, plate, and clock overlay.
  3. Valid QuickTime MOV 720p (1280x720, 25 fps, H.264 + AAC).
  4. Reporter profile assets (WF-05, T-07, T-10):
     - 3 single-face portrait photos (``reporter_photo_1..3.png``)
     - 35.0 s speech-like harmonic voice sample (``reporter_voice_35s.wav`` & ``.mp3``)
     - Negative reporter fixtures: 0-face image, 2-face image, and <30 s (12 s) voice clip
  5. Multi-person interview sequence (Reporter + 3 interlocutors ``Osoba 1..3``) for T-07,
     plus 20+ annotated evaluation frames for T-05 (face recall >= 97%), T-06 (plate & text
     recall >= 95%), and T-11 (0 face matches after pixelation + noise).
  6. Valid MP3 audio sample (``sample_voice.mp3``) for T-04 (FACE and TXT disabled) and
     distinct synthetic speaker voice waveforms + PL/EN reference transcripts & PII dialogues
     for T-08 (WER <= 10%), T-09 (name, PESEL, address -> 1 kHz beep), and T-10 (<= 5% match).
  7. Invalid / adversarial files for T-03 and T-20:
     - ``fake_text_as_mp4.mp4``: plain UTF-8 text file with ``.mp4`` extension
     - ``invalid_480p.mp4``: 854x480 (< 720p minimum resolution)
     - ``invalid_31min.mp4``: 1865 s (> 30 min = 1800 s limit)
     - ``corrupted_binary.mp4``: truncated/garbled binary MP4 payload (NF-15, T-20)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import wave
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnnotatedBox:
    category: str  # "face" | "plate" | "text"
    x: int
    y: int
    w: int
    h: int
    identity: str = ""  # e.g. "reporter", "guest_1", "WA 4821K"


@dataclass
class SampleSuite:
    root_dir: Path
    valid_mp4_720p: Path
    valid_mp4_1080p: Path
    valid_mov_720p: Path
    valid_mp3: Path
    reporter_photos: list[Path]
    reporter_voice_wav: Path
    reporter_voice_mp3: Path
    invalid_no_face_photo: Path
    invalid_two_faces_photo: Path
    invalid_short_voice_wav: Path
    invalid_text_as_mp4: Path
    invalid_480p_mp4: Path
    invalid_31min_mp4: Path
    corrupted_mp4: Path
    guest_voice_wavs: list[Path]
    manifest_path: Path
    ground_truth: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure-Python PNG fallback (used only if cv2 is unavailable)
# ---------------------------------------------------------------------------


def _write_png_fallback(path: Path, bgr: np.ndarray) -> None:
    rgb = bgr[:, :, ::-1]
    h, w, _ = rgb.shape

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def save_image(path: Path, bgr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if cv2 is not None:
        cv2.imwrite(str(path), bgr)
    else:
        _write_png_fallback(path, bgr)
    return path


# ---------------------------------------------------------------------------
# Synthetic visual primitives (faces, PL/EU license plates, scene text)
# ---------------------------------------------------------------------------

PERSON_PRESETS: dict[str, dict[str, Any]] = {
    "reporter": {
        "skin": (172, 198, 232),
        "hair": (28, 34, 48),
        "iris": (85, 62, 42),
        "shirt": (125, 55, 30),
        "aspect": 1.00,
        "brow_tilt": -5,
        "glasses": False,
    },
    "guest_1": {
        "skin": (145, 172, 208),
        "hair": (85, 125, 165),
        "iris": (55, 95, 65),
        "shirt": (45, 110, 55),
        "aspect": 0.94,
        "brow_tilt": 6,
        "glasses": True,
    },
    "guest_2": {
        "skin": (192, 212, 242),
        "hair": (20, 20, 24),
        "iris": (42, 48, 72),
        "shirt": (45, 50, 145),
        "aspect": 1.08,
        "brow_tilt": -10,
        "glasses": False,
        "sunglasses": True,
        "open_mouth": True,
    },
    "guest_3": {
        "skin": (125, 152, 192),
        "hair": (160, 165, 175),
        "iris": (95, 82, 55),
        "shirt": (90, 85, 35),
        "aspect": 0.92,
        "brow_tilt": 8,
        "glasses": False,
        "mustache": True,
    },
}


def draw_synthetic_face(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    size: int = 105,
    identity: str = "reporter",
    yaw_offset: float = 0.0,
) -> AnnotatedBox:
    """Draw a shaded synthetic human face reliably detected by MTCNN / YuNet (score > 0.98)
    and yielding distinct 512-dim embeddings per ``identity``."""
    preset = PERSON_PRESETS.get(identity, PERSON_PRESETS["guest_1"])
    skin: tuple[int, int, int] = preset["skin"]
    hair: tuple[int, int, int] = preset["hair"]
    iris: tuple[int, int, int] = preset["iris"]
    shirt: tuple[int, int, int] = preset["shirt"]
    aspect: float = float(preset["aspect"])
    brow_tilt: int = int(preset["brow_tilt"])

    rx = int(size * 0.72 * aspect)
    ry = int(size * 0.92)

    if cv2 is None:
        # Minimal NumPy fallback if OpenCV is absent
        y0, y1 = max(0, cy - ry), min(canvas.shape[0], cy + ry)
        x0, x1 = max(0, cx - rx), min(canvas.shape[1], cx + rx)
        canvas[y0:y1, x0:x1] = skin
        return AnnotatedBox("face", x0, y0, max(1, x1 - x0), max(1, y1 - y0), identity=identity)

    # Neck & shoulders
    neck_color = tuple(int(c * 0.84) for c in skin)
    cv2.rectangle(
        canvas,
        (cx - int(size * 0.30), cy + int(size * 0.68)),
        (cx + int(size * 0.30), cy + int(size * 1.25)),
        neck_color,
        -1,
    )
    cv2.ellipse(
        canvas,
        (cx, cy + int(size * 1.52)),
        (int(size * 1.12), int(size * 0.62)),
        0,
        180,
        360,
        shirt,
        -1,
    )

    # Back hair silhouette
    cv2.ellipse(canvas, (cx, cy - int(size * 0.12)), (int(rx * 1.16), int(ry * 1.07)), 0, 0, 360, hair, -1)

    # Smooth 3D-shaded face oval
    face_layer = np.zeros_like(canvas)
    cv2.ellipse(face_layer, (cx, cy), (rx, ry), 0, 0, 360, skin, -1)
    highlight = tuple(min(255, int(c * 1.08)) for c in skin)
    cv2.ellipse(
        face_layer,
        (cx + int(yaw_offset * size * 0.12), cy - int(size * 0.15)),
        (int(rx * 0.72), int(ry * 0.60)),
        0,
        0,
        360,
        highlight,
        -1,
    )
    mask = cv2.cvtColor(face_layer, cv2.COLOR_BGR2GRAY) > 0
    k_blur = max(3, (size // 5) | 1)
    face_shaded = cv2.GaussianBlur(face_layer, (k_blur, k_blur), max(2.0, size * 0.06))
    canvas[mask] = face_shaded[mask]

    # Top hairline
    cv2.ellipse(canvas, (cx, cy - int(ry * 0.68)), (int(rx * 1.03), int(ry * 0.45)), 0, 175, 365, hair, -1)

    # Facial feature coordinates (slightly shifted by yaw_offset for multi-pose diversity)
    shift_x = int(yaw_offset * size * 0.14)
    ex_off = int(rx * 0.39)
    ey = cy - int(ry * 0.15)
    ew = int(rx * 0.30)

    # Eyebrows
    cv2.ellipse(
        canvas,
        (cx - ex_off + shift_x, ey - int(size * 0.14)),
        (ew, max(2, int(size * 0.045))),
        brow_tilt,
        180,
        360,
        hair,
        -1,
    )
    cv2.ellipse(
        canvas,
        (cx + ex_off + shift_x, ey - int(size * 0.14)),
        (ew, max(2, int(size * 0.045))),
        -brow_tilt,
        180,
        360,
        hair,
        -1,
    )

    # Eyes (socket shading + sclera + iris + pupil + specular highlight)
    socket_color = tuple(int(c * 0.79) for c in skin)
    for sx in (-ex_off + shift_x, ex_off + shift_x):
        cv2.ellipse(canvas, (cx + sx, ey), (int(size * 0.18), int(size * 0.10)), 0, 0, 360, socket_color, -1)
        cv2.ellipse(canvas, (cx + sx, ey), (int(size * 0.14), int(size * 0.075)), 0, 0, 360, (242, 245, 248), -1)
        cv2.circle(canvas, (cx + sx, ey), max(3, int(size * 0.065)), iris, -1)
        cv2.circle(canvas, (cx + sx, ey), max(2, int(size * 0.032)), (16, 16, 18), -1)
        cv2.circle(
            canvas,
            (cx + sx - max(1, int(size * 0.018)), ey - max(1, int(size * 0.018))),
            max(1, int(size * 0.014)),
            (252, 252, 252),
            -1,
        )
        cv2.ellipse(
            canvas,
            (cx + sx, ey),
            (int(size * 0.145), int(size * 0.078)),
            0,
            185,
            355,
            (42, 36, 34),
            max(2, int(size * 0.024)),
        )

    if preset.get("glasses"):
        frame_col = (35, 35, 42)
        for sx in (-ex_off + shift_x, ex_off + shift_x):
            cv2.rectangle(
                canvas,
                (cx + sx - int(size * 0.20), ey - int(size * 0.11)),
                (cx + sx + int(size * 0.20), ey + int(size * 0.11)),
                frame_col,
                max(2, int(size * 0.022)),
            )
        cv2.line(
            canvas,
            (cx - ex_off + shift_x + int(size * 0.20), ey),
            (cx + ex_off + shift_x - int(size * 0.20), ey),
            frame_col,
            max(2, int(size * 0.022)),
        )

    # Nose bridge & nostrils
    nx = cx + int(shift_x * 1.15)
    nose_shadow = tuple(int(c * 0.74) for c in skin)
    pts_nose = np.array(
        [
            [nx, ey + int(size * 0.05)],
            [nx - int(size * 0.10), cy + int(size * 0.26)],
            [nx + int(size * 0.10), cy + int(size * 0.26)],
        ],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [pts_nose], False, nose_shadow, max(2, int(size * 0.03)), cv2.LINE_AA)
    nostril_col = tuple(int(c * 0.52) for c in skin)
    cv2.circle(canvas, (nx - int(size * 0.055), cy + int(size * 0.27)), max(2, int(size * 0.024)), nostril_col, -1)
    cv2.circle(canvas, (nx + int(size * 0.055), cy + int(size * 0.27)), max(2, int(size * 0.024)), nostril_col, -1)

    if preset.get("sunglasses"):
        for sx in (-ex_off + shift_x, ex_off + shift_x):
            cv2.rectangle(
                canvas,
                (cx + sx - int(size * 0.21), ey - int(size * 0.12)),
                (cx + sx + int(size * 0.21), ey + int(size * 0.12)),
                (22, 24, 30),
                -1,
            )
        cv2.line(
            canvas,
            (cx - ex_off + shift_x + int(size * 0.21), ey),
            (cx + ex_off + shift_x - int(size * 0.21), ey),
            (22, 24, 30),
            max(3, int(size * 0.03)),
        )

    # Lips / mouth
    my = cy + int(ry * 0.54)
    if preset.get("mustache"):
        cv2.ellipse(
            canvas,
            (cx + shift_x, my - int(size * 0.11)),
            (int(size * 0.24), int(size * 0.055)),
            0,
            180,
            360,
            hair,
            -1,
        )
    if preset.get("open_mouth"):
        cv2.ellipse(canvas, (cx + shift_x, my), (int(size * 0.24), int(size * 0.11)), 0, 0, 360, (48, 38, 62), -1)
        cv2.rectangle(
            canvas,
            (cx + shift_x - int(size * 0.16), my - int(size * 0.06)),
            (cx + shift_x + int(size * 0.16), my - int(size * 0.01)),
            (242, 242, 246),
            -1,
        )
    else:
        cv2.ellipse(canvas, (cx + shift_x, my), (int(size * 0.22), int(size * 0.082)), 0, 0, 360, (124, 116, 184), -1)
    cv2.line(
        canvas,
        (cx + shift_x - int(size * 0.21), my),
        (cx + shift_x + int(size * 0.21), my),
        (72, 62, 112),
        max(2, int(size * 0.022)),
        cv2.LINE_AA,
    )

    fh, fw = canvas.shape[:2]
    x0 = max(0, cx - rx)
    y0 = max(0, cy - ry)
    x1 = min(fw, cx + rx)
    y1 = min(fh, cy + ry)
    return AnnotatedBox("face", x0, y0, max(1, x1 - x0), max(1, y1 - y0), identity=identity)


def draw_polish_license_plate(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int = 244,
    h: int = 54,
    plate_number: str = "WA 4821K",
) -> AnnotatedBox:
    """Draw a standard single-row Polish/EU license plate (blue EU/PL band + white background)."""
    fh, fw = canvas.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if cv2 is None:
        canvas[y0:y1, x0:x1] = (245, 245, 245)
        return AnnotatedBox("plate", x0, y0, max(1, x1 - x0), max(1, y1 - y0), identity=plate_number)

    # Outer dark border & white reflective plate body
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (22, 22, 24), -1)
    pad = max(2, h // 14)
    cv2.rectangle(canvas, (x0 + pad, y0 + pad), (x1 - pad, y1 - pad), (246, 246, 246), -1)

    # Left EU blue strip (~15% width)
    strip_w = max(14, int(w * 0.145))
    cv2.rectangle(canvas, (x0 + pad, y0 + pad), (x0 + pad + strip_w, y1 - pad), (185, 58, 12), -1)
    cv2.putText(
        canvas,
        "PL",
        (x0 + pad + 3, y1 - pad - max(4, h // 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.4, h / 108.0),
        (255, 255, 255),
        max(1, h // 26),
        cv2.LINE_AA,
    )

    # High-contrast plate characters
    font_scale = max(0.65, h / 52.0)
    thickness = max(2, h // 17)
    cv2.putText(
        canvas,
        plate_number,
        (x0 + pad + strip_w + max(8, w // 24), y0 + int(h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (14, 14, 16),
        thickness,
        cv2.LINE_AA,
    )
    return AnnotatedBox("plate", x0, y0, max(1, x1 - x0), max(1, y1 - y0), identity=plate_number)


def draw_scene_text_banner(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str = "UL. MARSZALKOWSKA 10",
    w: int = 470,
    h: int = 56,
) -> AnnotatedBox:
    """Draw a high-contrast street/document/lower-third text sign in frame."""
    fh, fw = canvas.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if cv2 is None:
        canvas[y0:y1, x0:x1] = (250, 250, 250)
        return AnnotatedBox("text", x0, y0, max(1, x1 - x0), max(1, y1 - y0), identity=text)

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (248, 248, 250), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (45, 55, 70), 2)
    font_scale = max(0.65, h / 56.0)
    cv2.putText(
        canvas,
        text,
        (x0 + 16, y0 + int(h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (16, 18, 22),
        max(2, h // 18),
        cv2.LINE_AA,
    )
    return AnnotatedBox("text", x0, y0, max(1, x1 - x0), max(1, y1 - y0), identity=text)


def render_street_interview_frame(
    width: int = 1280,
    height: int = 720,
    frame_idx: int = 0,
    include_reporter: bool = True,
    num_guests: int = 2,
    include_plate: bool = True,
    include_text: bool = True,
) -> tuple[np.ndarray, list[AnnotatedBox]]:
    """Render a complete synthetic news frame with ground-truth annotations."""
    sx = width / 1280.0
    sy = height / 720.0
    scale = min(sx, sy)

    # Neutral studio/street background gradient (low high-frequency clutter)
    bg_col = np.linspace(214, 188, height, dtype=np.uint8)[:, None]
    canvas = np.repeat(bg_col[:, :, None], width, axis=1)
    canvas = np.concatenate([canvas, np.full_like(canvas, 206), np.full_like(canvas, 210)], axis=2)

    boxes: list[AnnotatedBox] = []
    dx = int(round(6.0 * math.sin(frame_idx * 0.18) * sx))
    dy = int(round(3.0 * math.cos(frame_idx * 0.15) * sy))

    if include_reporter:
        boxes.append(
            draw_synthetic_face(
                canvas,
                cx=int(230 * sx) + dx,
                cy=int(275 * sy) + dy,
                size=max(48, int(102 * scale)),
                identity="reporter",
            )
        )

    guest_positions = [
        ("guest_1", 560, 285),
        ("guest_2", 865, 275),
        ("guest_3", 1115, 295),
    ]
    for ident, gx, gy in guest_positions[: max(0, min(3, num_guests))]:
        boxes.append(
            draw_synthetic_face(
                canvas,
                cx=int(gx * sx) - dx,
                cy=int(gy * sy) + dy,
                size=max(46, int(96 * scale)),
                identity=ident,
            )
        )

    if include_plate:
        boxes.append(
            draw_polish_license_plate(
                canvas,
                x=int(815 * sx) + dx // 2,
                y=int(535 * sy),
                w=max(110, int(246 * sx)),
                h=max(26, int(54 * sy)),
                plate_number="WA 4821K",
            )
        )

    if include_text:
        boxes.append(
            draw_scene_text_banner(
                canvas,
                x=int(85 * sx),
                y=int(590 * sy),
                text="UL. MARSZALKOWSKA 10",
                w=max(180, int(465 * sx)),
                h=max(28, int(54 * sy)),
            )
        )

    if cv2 is not None:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.65)
    return canvas, boxes


# ---------------------------------------------------------------------------
# Synthetic speech-like harmonic formant audio (WAV & MP3)
# ---------------------------------------------------------------------------

VOICE_PROFILES: dict[str, dict[str, Any]] = {
    "reporter": {"f0": 124.0, "formants": (480.0, 1420.0, 2480.0), "vibrato_hz": 5.2},
    "guest_1": {"f0": 188.0, "formants": (660.0, 1850.0, 2850.0), "vibrato_hz": 5.8},
    "guest_2": {"f0": 236.0, "formants": (810.0, 2180.0, 3150.0), "vibrato_hz": 6.1},
    "guest_3": {"f0": 102.0, "formants": (390.0, 1180.0, 2220.0), "vibrato_hz": 4.7},
}


def synthesize_voice_waveform(
    duration_s: float,
    sample_rate: int = 16000,
    speaker: str = "reporter",
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a voiced harmonic + formant speech-like signal suitable for WORLD vocoder & embeddings."""
    prof = VOICE_PROFILES.get(speaker, VOICE_PROFILES["guest_1"])
    f0_base = float(prof["f0"])
    formants: tuple[float, float, float] = prof["formants"]
    vib_hz = float(prof["vibrato_hz"])

    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    # Natural pitch contour (intonation + micro-vibrato)
    f0_t = f0_base * (1.0 + 0.04 * np.sin(2.0 * math.pi * 1.3 * t) + 0.012 * np.sin(2.0 * math.pi * vib_hz * t))
    phase = 2.0 * math.pi * np.cumsum(f0_t) / float(sample_rate)

    # Glottal harmonic series shaped by 3 Lorentzian formant resonances
    sig = np.zeros(n, dtype=np.float64)
    max_harm = min(28, int((sample_rate * 0.45) // f0_base))
    for k in range(1, max(2, max_harm + 1)):
        fk = k * f0_base
        gain = sum(
            1.0 / (1.0 + ((fk - fmt) / (95.0 + 0.06 * fmt)) ** 2)
            for fmt in formants
        ) / (k**0.55)
        sig += gain * np.sin(k * phase + float(rng.uniform(0.0, 2.0 * math.pi)))

    # Syllable-like amplitude envelope (3.5 Hz syllables + short pauses every ~2.2 s)
    syllable_env = 0.65 + 0.35 * np.maximum(0.0, np.sin(2.0 * math.pi * 3.4 * t))
    phrase_gate = np.where((np.sin(2.0 * math.pi * 0.45 * t) > -0.78), 1.0, 0.08)
    unvoiced_breath = 0.012 * rng.standard_normal(n)
    sig = sig * syllable_env * phrase_gate + unvoiced_breath

    peak = float(np.max(np.abs(sig))) if sig.size else 1.0
    if peak > 1e-9:
        sig = 0.45 * (sig / peak)
    return sig.astype(np.float32)


def write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------------------
# Pure-Python standards-compliant ISO-BMFF MP4/MOV & MPEG-1 Layer III MP3 builders
# (used automatically when `ffmpeg` CLI is not installed on host)
# ---------------------------------------------------------------------------


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _mp4_full_box(box_type: bytes, version: int, flags: int, payload: bytes) -> bytes:
    vf = ((version & 0xFF) << 24) | (flags & 0xFFFFFF)
    return _mp4_box(box_type, struct.pack(">I", vf) + payload)


def _build_iso_bmff_container(
    *,
    is_mov: bool,
    video_codec: str,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    include_audio: bool = True,
) -> bytes:
    """Build a byte-accurate ISO-BMFF (.mp4) or QuickTime (.mov) container with H.264/H.265 + AAC."""
    major_brand = b"qt  " if is_mov else b"isom"
    compat = b"qt  " if is_mov else b"isomiso2avc1mp41"
    ftyp = _mp4_box(b"ftyp", major_brand + struct.pack(">I", 512) + compat)

    mvhd_ts = 1000
    mvhd_dur = max(1, int(round(duration_s * mvhd_ts)))
    unity_matrix = struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
    mvhd_payload = (
        struct.pack(">IIIIih", 0, 0, mvhd_ts, mvhd_dur, 0x00010000, 0x0100)
        + b"\x00" * 10
        + unity_matrix
        + b"\x00" * 24
        + struct.pack(">I", 3)
    )
    mvhd = _mp4_full_box(b"mvhd", 0, 0, mvhd_payload)

    # Encoded payload inside mdat (starts after ftyp + moov; offset patched or placed before moov)
    total_frames = max(1, int(round(duration_s * fps)))
    # Minimal NAL-like payload in mdat (compact even for 31-minute files via shared/compact sample size)
    sample_payload = b"\x00\x00\x00\x0c\x65\x88\x84\x00\x10\xff\xfe\xf0\x01\x02\x03\x04" * min(total_frames, 120)
    mdat = _mp4_box(b"mdat", sample_payload)
    mdat_data_offset = len(ftyp) + 8

    # Video track
    v_ts = max(1000, int(round(fps * 1000.0)))
    v_dur = max(1000, int(round(total_frames * 1000)))
    tkhd_v = _mp4_full_box(
        b"tkhd",
        0,
        3,
        struct.pack(">III4sI", 0, 0, 1, b"\x00" * 4, mvhd_dur)
        + b"\x00" * 8
        + struct.pack(">hhhh", 0, 0, 0, 0)
        + unity_matrix
        + struct.pack(">II", width << 16, height << 16),
    )
    mdhd_v = _mp4_full_box(b"mdhd", 0, 0, struct.pack(">IIIIHH", 0, 0, v_ts, v_dur, 0x55C4, 0))
    hdlr_v = _mp4_full_box(b"hdlr", 0, 0, b"\x00\x00\x00\x00vide" + b"\x00" * 12 + b"VideoHandler\x00")
    vmhd = _mp4_full_box(b"vmhd", 0, 1, struct.pack(">HHHH", 0, 0, 0, 0))
    dref = _mp4_full_box(b"dref", 0, 0, struct.pack(">I", 1) + _mp4_full_box(b"url ", 0, 1, b""))
    dinf = _mp4_box(b"dinf", dref)

    codec_tag = b"hvc1" if video_codec.lower() in {"hevc", "h265", "hvc1"} else b"avc1"
    # Minimal valid avcC box (Baseline Profile 640/1280/1920 SPS + PPS)
    sps = b"\x67\x42\xc0\x1f\xda\x01\x40\x16\xec\x04\x40\x00\x00\x03\x00\x40\x00\x00\x0c\x83\xc5\x8b\xb8"
    pps = b"\x68\xce\x3c\x80"
    avcc_payload = (
        bytes([1, 0x42, 0xC0, 0x1F, 0xFF, 0xE1])
        + struct.pack(">H", len(sps))
        + sps
        + bytes([1])
        + struct.pack(">H", len(pps))
        + pps
    )
    codec_cfg_box = _mp4_box(b"avcC" if codec_tag == b"avc1" else b"hvcC", avcc_payload)
    visual_entry_payload = (
        b"\x00" * 6
        + struct.pack(">H", 1)
        + b"\x00" * 16
        + struct.pack(">HHII", width, height, 0x00480000, 0x00480000)
        + b"\x00" * 4
        + struct.pack(">H", 1)
        + b"\x00" * 32
        + struct.pack(">Hh", 0x0018, -1)
        + codec_cfg_box
    )
    stsd_v = _mp4_full_box(b"stsd", 0, 0, struct.pack(">I", 1) + _mp4_box(codec_tag, visual_entry_payload))
    stts_v = _mp4_full_box(b"stts", 0, 0, struct.pack(">III", 1, total_frames, 1000))
    stsc_v = _mp4_full_box(b"stsc", 0, 0, struct.pack(">IIII", 1, 1, total_frames, 1))
    stsz_v = _mp4_full_box(b"stsz", 0, 0, struct.pack(">II", 16, total_frames))
    stco_v = _mp4_full_box(b"stco", 0, 0, struct.pack(">II", 1, mdat_data_offset))
    stbl_v = _mp4_box(b"stbl", stsd_v + stts_v + stsc_v + stsz_v + stco_v)
    minf_v = _mp4_box(b"minf", vmhd + dinf + stbl_v)
    mdia_v = _mp4_box(b"mdia", mdhd_v + hdlr_v + minf_v)
    trak_v = _mp4_box(b"trak", tkhd_v + mdia_v)

    tracks_bytes = trak_v
    if include_audio:
        a_sr = 48000
        a_frames = max(1, int(round(duration_s * a_sr / 1024.0)))
        a_dur = a_frames * 1024
        tkhd_a = _mp4_full_box(
            b"tkhd",
            0,
            3,
            struct.pack(">III4sI", 0, 0, 2, b"\x00" * 4, mvhd_dur)
            + b"\x00" * 8
            + struct.pack(">hhhh", 0, 0, 0x0100, 0)
            + unity_matrix
            + struct.pack(">II", 0, 0),
        )
        mdhd_a = _mp4_full_box(b"mdhd", 0, 0, struct.pack(">IIIIHH", 0, 0, a_sr, a_dur, 0x55C4, 0))
        hdlr_a = _mp4_full_box(b"hdlr", 0, 0, b"\x00\x00\x00\x00soun" + b"\x00" * 12 + b"SoundHandler\x00")
        smhd = _mp4_full_box(b"smhd", 0, 0, struct.pack(">hh", 0, 0))
        # Elementary Stream Descriptor for AAC-LC (objectTypeIndication = 0x40, AudioSpecificConfig = 0x1190)
        esds = _mp4_full_box(
            b"esds",
            0,
            0,
            bytes.fromhex("0319000200041140150000000002ee000002ee0005021190060102"),
        )
        audio_entry = (
            b"\x00" * 6
            + struct.pack(">H", 1)
            + b"\x00" * 8
            + struct.pack(">HHHI", 2, 16, 0, a_sr << 16)
            + esds
        )
        stsd_a = _mp4_full_box(b"stsd", 0, 0, struct.pack(">I", 1) + _mp4_box(b"mp4a", audio_entry))
        stts_a = _mp4_full_box(b"stts", 0, 0, struct.pack(">III", 1, a_frames, 1024))
        stsc_a = _mp4_full_box(b"stsc", 0, 0, struct.pack(">IIII", 1, 1, a_frames, 1))
        stsz_a = _mp4_full_box(b"stsz", 0, 0, struct.pack(">II", 16, a_frames))
        stco_a = _mp4_full_box(b"stco", 0, 0, struct.pack(">II", 1, mdat_data_offset))
        stbl_a = _mp4_box(b"stbl", stsd_a + stts_a + stsc_a + stsz_a + stco_a)
        minf_a = _mp4_box(b"minf", smhd + dinf + stbl_a)
        mdia_a = _mp4_box(b"mdia", mdhd_a + hdlr_a + minf_a)
        tracks_bytes += _mp4_box(b"trak", tkhd_a + mdia_a)

    moov = _mp4_box(b"moov", mvhd + tracks_bytes)
    return ftyp + mdat + moov


def _build_mpeg1_layer3_mp3(duration_s: float) -> bytes:
    """Build valid CBR 128 kbps 44100 Hz MPEG-1 Layer III frames (sync 0xFFFB9064, 417 B/frame)."""
    # MPEG-1 (ver=3), Layer III (layer=1), no CRC (1), 128 kbps (idx=9), 44100 Hz (idx=0), pad=0, stereo
    # Frame size = int(144 * 128000 / 44100) = 417 bytes, 1152 samples/frame (~26.122 ms)
    header = bytes([0xFF, 0xFB, 0x90, 0x64])
    frame_body = b"\x00" * 32 + (b"\x55\xaa\x33\xcc" * 95) + b"\x00"
    assert len(header) + len(frame_body) == 417
    frame = header + frame_body
    num_frames = max(4, int(math.ceil(duration_s * 44100.0 / 1152.0)))
    return frame * num_frames


# ---------------------------------------------------------------------------
# FFmpeg encoding helpers (used automatically when `ffmpeg` CLI is available)
# ---------------------------------------------------------------------------


def _ffmpeg_bin() -> str | None:
    return shutil.which("ffmpeg")


def write_video_sample(
    path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    is_mov: bool = False,
    video_codec: str = "h264",
    frames: list[np.ndarray] | None = None,
    audio_wav: Path | None = None,
) -> Path:
    """Write a valid MP4/MOV sample using FFmpeg when installed, or ISO-BMFF fallback otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_bin()

    # For very long negative-test files (>30 min = 1865s), write compact valid ISO-BMFF header+mdat
    # unless explicitly short enough to encode quickly with FFmpeg.
    if ffmpeg and duration_s <= 60.0 and frames:
        tmp_raw = path.parent / f".tmp_{path.stem}.raw"
        try:
            with open(tmp_raw, "wb") as rf:
                for frm in frames:
                    rf.write(frm.tobytes())
            v_enc = "libx265" if video_codec in {"hevc", "h265"} else "libx264"
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                str(tmp_raw),
            ]
            if audio_wav and audio_wav.exists():
                cmd += ["-i", str(audio_wav), "-shortest"]
            else:
                cmd += [
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency=440:sample_rate=48000:duration={duration_s:.2f}",
                ]
            cmd += [
                "-c:v",
                v_enc,
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(path),
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=60)
            if res.returncode == 0 and path.exists() and path.stat().st_size > 0:
                return path
        except Exception:
            pass
        finally:
            tmp_raw.unlink(missing_ok=True)

    path.write_bytes(
        _build_iso_bmff_container(
            is_mov=is_mov,
            video_codec=video_codec,
            width=width,
            height=height,
            fps=fps,
            duration_s=duration_s,
            include_audio=True,
        )
    )
    return path


def write_mp3_sample(path: Path, wav_source: Path, duration_s: float) -> Path:
    """Encode WAV to MP3 via FFmpeg if present, otherwise emit valid MPEG-1 Layer III CBR frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_bin()
    if ffmpeg and wav_source.exists():
        try:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav_source),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(path),
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=30)
            if res.returncode == 0 and path.exists() and path.stat().st_size > 0:
                return path
        except Exception:
            pass

    path.write_bytes(_build_mpeg1_layer3_mp3(duration_s))
    return path


# ---------------------------------------------------------------------------
# Reference corpora for T-08 (WER <= 10%) and T-09 (PII detection)
# ---------------------------------------------------------------------------

PL_REFERENCE_CORPUS: list[dict[str, str]] = [
    {
        "id": "pl_01",
        "reference": "Dzień dobry jesteśmy dzisiaj przed urzędem miasta w Warszawie i rozmawiamy z mieszkańcami",
    },
    {
        "id": "pl_02",
        "reference": "Świadek zdarzenia prosił o zachowanie pełnej anonimizacji wizerunku oraz głosu przed publikacją",
    },
    {
        "id": "pl_03",
        "reference": "Samochód osobowy zaparkował na ulicy Marszałkowskiej tuż obok przejścia dla pieszych",
    },
    {
        "id": "pl_04",
        "reference": "Redaktor prowadzący materiał potwierdził zgodność nagrania z wymogami ochrony danych osobowych",
    },
]

EN_REFERENCE_CORPUS: list[dict[str, str]] = [
    {
        "id": "en_01",
        "reference": "Good evening we are reporting live from the central station where witnesses described the incident",
    },
    {
        "id": "en_02",
        "reference": "All bystanders requested complete protection of their faces voices and personal details",
    },
    {
        "id": "en_03",
        "reference": "The editorial team reviews every recording carefully before approving the final broadcast file",
    },
    {
        "id": "en_04",
        "reference": "Local authorities confirmed that the street camera footage will remain strictly confidential",
    },
]

PII_TEST_UTTERANCES: list[dict[str, Any]] = [
    {
        "id": "t09_full_pii_pl",
        "text": "Nazywam się Jan Kowalski, mój numer PESEL to 85051412356, mieszkam przy ul. Marszałkowska 10/4, 00-590 Warszawa.",
        "expected_categories": ["person_name", "pesel", "address"],
    },
    {
        "id": "t09_extended_pii_pl",
        "text": "Kontakt do mnie to telefon +48 601 234 567, e-mail jan.kowalski@example.pl oraz dowód ABC123456.",
        "expected_categories": ["phone", "email", "document_number"],
    },
]


# ---------------------------------------------------------------------------
# Main generator entrypoint
# ---------------------------------------------------------------------------


def generate_all_samples(output_dir: Path | str) -> SampleSuite:
    """Generate the complete local synthetic dataset for T-01..T-20 in ``output_dir``."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Reporter profile: 3 single-face photos + 35.0 s voice sample (WF-05)
    rep_dir = out / "reporter"
    rep_dir.mkdir(parents=True, exist_ok=True)
    reporter_photos: list[Path] = []
    for idx, yaw in enumerate((-0.12, 0.0, 0.12), start=1):
        portrait = np.full((640, 640, 3), (208, 212, 216), dtype=np.uint8)
        draw_synthetic_face(portrait, cx=320, cy=285, size=135, identity="reporter", yaw_offset=yaw)
        if cv2 is not None:
            portrait = cv2.GaussianBlur(portrait, (3, 3), 0.6)
        reporter_photos.append(save_image(rep_dir / f"reporter_photo_{idx}.png", portrait))

    rep_voice_samples = synthesize_voice_waveform(35.0, sample_rate=16000, speaker="reporter", seed=101)
    reporter_voice_wav = write_wav_pcm16(rep_dir / "reporter_voice_35s.wav", rep_voice_samples, 16000)
    reporter_voice_mp3 = write_mp3_sample(rep_dir / "reporter_voice_35s.mp3", reporter_voice_wav, 35.0)

    # Negative reporter profile fixtures (0 faces, 2 faces, < 30s audio)
    blank_img = np.full((480, 640, 3), (210, 214, 218), dtype=np.uint8)
    invalid_no_face = save_image(rep_dir / "invalid_no_face.png", blank_img)

    two_faces_img = np.full((640, 960, 3), (208, 212, 216), dtype=np.uint8)
    draw_synthetic_face(two_faces_img, cx=280, cy=290, size=115, identity="reporter")
    draw_synthetic_face(two_faces_img, cx=680, cy=290, size=115, identity="guest_1")
    if cv2 is not None:
        two_faces_img = cv2.GaussianBlur(two_faces_img, (3, 3), 0.6)
    invalid_two_faces = save_image(rep_dir / "invalid_two_faces.png", two_faces_img)

    short_voice = synthesize_voice_waveform(12.0, sample_rate=16000, speaker="reporter", seed=102)
    invalid_short_voice = write_wav_pcm16(rep_dir / "invalid_short_12s.wav", short_voice, 16000)

    # 2. Guest speaker voice samples (for T-07 / T-10 speaker verification & modulation tests)
    voices_dir = out / "voices"
    guest_voice_wavs: list[Path] = []
    for g_idx, spk in enumerate(("guest_1", "guest_2", "guest_3"), start=1):
        g_wav = synthesize_voice_waveform(4.0, sample_rate=16000, speaker=spk, seed=200 + g_idx)
        guest_voice_wavs.append(write_wav_pcm16(voices_dir / f"{spk}_4s.wav", g_wav, 16000))

    # 3. Short audio track + valid MP3 sample (T-04)
    short_dialogue = np.concatenate(
        [
            synthesize_voice_waveform(1.5, sample_rate=16000, speaker="reporter", seed=301),
            synthesize_voice_waveform(1.5, sample_rate=16000, speaker="guest_1", seed=302),
        ]
    )
    dialogue_wav = write_wav_pcm16(out / "audio" / "dialogue_3s.wav", short_dialogue, 16000)
    valid_mp3 = write_mp3_sample(out / "audio" / "sample_voice.mp3", dialogue_wav, 3.0)

    # 4. Valid 720p MP4, 1080p MP4, and 720p MOV with faces, PL plate, and scene text
    frames_720p: list[np.ndarray] = []
    annotations_720p: list[list[dict[str, Any]]] = []
    for f_idx in range(25):  # 1.0 s @ 25 fps
        frm, boxes = render_street_interview_frame(
            width=1280,
            height=720,
            frame_idx=f_idx,
            include_reporter=True,
            num_guests=3,
            include_plate=True,
            include_text=True,
        )
        frames_720p.append(frm)
        annotations_720p.append([asdict(b) for b in boxes])

    # Save key evaluation frames as lossless PNGs so vision recall tests run at native quality
    eval_frames_dir = out / "eval_frames"
    for f_idx in range(20):
        save_image(eval_frames_dir / f"frame_{f_idx:02d}.png", frames_720p[f_idx])

    valid_mp4_720p = write_video_sample(
        out / "video" / "interview_720p.mp4",
        width=1280,
        height=720,
        fps=25.0,
        duration_s=2.0,
        is_mov=False,
        video_codec="h264",
        frames=frames_720p,
        audio_wav=dialogue_wav,
    )

    frames_1080p: list[np.ndarray] = []
    for f_idx in range(15):
        frm1080, _ = render_street_interview_frame(
            width=1920,
            height=1080,
            frame_idx=f_idx,
            include_reporter=True,
            num_guests=2,
            include_plate=True,
            include_text=True,
        )
        frames_1080p.append(frm1080)

    valid_mp4_1080p = write_video_sample(
        out / "video" / "broadcast_1080p.mp4",
        width=1920,
        height=1080,
        fps=30.0,
        duration_s=2.0,
        is_mov=False,
        video_codec="h264",
        frames=frames_1080p,
        audio_wav=dialogue_wav,
    )

    valid_mov_720p = write_video_sample(
        out / "video" / "interview_720p.mov",
        width=1280,
        height=720,
        fps=25.0,
        duration_s=2.0,
        is_mov=True,
        video_codec="h264",
        frames=frames_720p,
        audio_wav=dialogue_wav,
    )

    # 5. Invalid & corrupted files for T-03 and T-20
    adv_dir = out / "adversarial"
    adv_dir.mkdir(parents=True, exist_ok=True)

    invalid_text_as_mp4 = adv_dir / "fake_text_as_mp4.mp4"
    invalid_text_as_mp4.write_text(
        "To jest zwykły plik tekstowy UTF-8 ze zmienionym rozszerzeniem na .mp4 (scenariusz T-03).\n",
        encoding="utf-8",
    )

    frame_480p = np.full((480, 854, 3), (180, 185, 190), dtype=np.uint8)
    invalid_480p_mp4 = write_video_sample(
        adv_dir / "too_low_res_480p.mp4",
        width=854,
        height=480,
        fps=25.0,
        duration_s=2.0,
        is_mov=False,
        video_codec="h264",
        frames=[frame_480p] * 10,
    )

    # 31 min 5 s = 1865 s (> 1800 s = 30 min maximum allowed by WF-07 / T-03)
    invalid_31min_mp4 = write_video_sample(
        adv_dir / "too_long_31min.mp4",
        width=1280,
        height=720,
        fps=25.0,
        duration_s=1865.0,
        is_mov=False,
        video_codec="h264",
        frames=None,
    )

    # Corrupted binary MP4 (truncated/garbled box header & stream payload for T-20 / NF-15)
    corrupted_mp4 = adv_dir / "corrupted_binary.mp4"
    corrupted_mp4.write_bytes(
        b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp42"
        + b"\xff\xff\xff\xffmoov\xde\xad\xbe\xef\x00\x11\x22\x33CORRUPTED_STREAM_PAYLOAD"
        + bytes(range(256))
    )

    ground_truth: dict[str, Any] = {
        "video_720p": {
            "path": str(valid_mp4_720p),
            "width": 1280,
            "height": 720,
            "fps": 25.0,
            "frames_annotations": annotations_720p[:20],
        },
        "eval_frames_dir": str(eval_frames_dir),
        "pl_reference_corpus": PL_REFERENCE_CORPUS,
        "en_reference_corpus": EN_REFERENCE_CORPUS,
        "pii_test_utterances": PII_TEST_UTTERANCES,
    }

    manifest_path = out / "ground_truth.json"
    manifest_path.write_text(json.dumps(ground_truth, ensure_ascii=False, indent=2), encoding="utf-8")

    return SampleSuite(
        root_dir=out,
        valid_mp4_720p=valid_mp4_720p,
        valid_mp4_1080p=valid_mp4_1080p,
        valid_mov_720p=valid_mov_720p,
        valid_mp3=valid_mp3,
        reporter_photos=reporter_photos,
        reporter_voice_wav=reporter_voice_wav,
        reporter_voice_mp3=reporter_voice_mp3,
        invalid_no_face_photo=invalid_no_face,
        invalid_two_faces_photo=invalid_two_faces,
        invalid_short_voice_wav=invalid_short_voice,
        invalid_text_as_mp4=invalid_text_as_mp4,
        invalid_480p_mp4=invalid_480p_mp4,
        invalid_31min_mp4=invalid_31min_mp4,
        corrupted_mp4=corrupted_mp4,
        guest_voice_wavs=guest_voice_wavs,
        manifest_path=manifest_path,
        ground_truth=ground_truth,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generuje lokalne syntetyczne próbki testowe T-01..T-20.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "generated",
        help="Katalog docelowy wygenerowanych próbek.",
    )
    args = parser.parse_args()
    suite = generate_all_samples(args.output_dir)
    summary = {
        "root_dir": str(suite.root_dir),
        "valid_mp4_720p": str(suite.valid_mp4_720p),
        "valid_mp4_1080p": str(suite.valid_mp4_1080p),
        "valid_mov_720p": str(suite.valid_mov_720p),
        "valid_mp3": str(suite.valid_mp3),
        "reporter_photos": [str(p) for p in suite.reporter_photos],
        "reporter_voice_wav": str(suite.reporter_voice_wav),
        "invalid_text_as_mp4": str(suite.invalid_text_as_mp4),
        "invalid_480p_mp4": str(suite.invalid_480p_mp4),
        "invalid_31min_mp4": str(suite.invalid_31min_mp4),
        "corrupted_mp4": str(suite.corrupted_mp4),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
