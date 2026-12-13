"""Fail-safe Polish replacement slate (1080p) and audio silence generators.

All assets are synthesized strictly in memory (zero disk writes, NF-11).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

FAILSAFE_HEADLINE_PL = "Transmisja chwilowo niedostępna — trwa bezpieczne przetwarzanie"
FAILSAFE_SUBTITLE_PL = (
    "ReportersWatch — tryb awaryjny ochrony danych osobowych (RODO)"
)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def _load_font(size: int):
    from PIL import ImageFont

    for font_path in _FONT_CANDIDATES:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_text(draw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


@lru_cache(maxsize=8)
def render_failsafe_slate_bgr(
    width: int = 1920,
    height: int = 1080,
    headline: str = FAILSAFE_HEADLINE_PL,
    subtitle: str = FAILSAFE_SUBTITLE_PL,
) -> np.ndarray:
    """Render an in-memory BGR24 fail-safe slate with high-contrast Polish notice."""
    try:
        from PIL import Image, ImageDraw

        # Dark slate background (#101828) for WCAG-friendly contrast >= 12:1
        img = Image.new("RGB", (width, height), color=(16, 24, 40))
        draw = ImageDraw.Draw(img)

        # Top and bottom amber safety stripes (#F59E0B)
        bar_h = max(8, height // 54)
        draw.rectangle([0, 0, width, bar_h], fill=(245, 158, 11))
        draw.rectangle([0, height - bar_h, width, height], fill=(245, 158, 11))

        # Centered bordered card (#1D2939)
        pad_x = int(width * 0.08)
        pad_y = int(height * 0.22)
        draw.rectangle(
            [pad_x, pad_y, width - pad_x, height - pad_y],
            fill=(29, 41, 57),
            outline=(245, 158, 11),
            width=max(2, width // 480),
        )

        # Shield / warning triangle emblem
        cx = width // 2
        icon_top = pad_y + int((height - 2 * pad_y) * 0.14)
        icon_size = max(24, height // 14)
        draw.polygon(
            [
                (cx, icon_top),
                (cx - icon_size, icon_top + int(icon_size * 1.5)),
                (cx + icon_size, icon_top + int(icon_size * 1.5)),
            ],
            fill=(245, 158, 11),
        )
        # Exclamation mark inside triangle
        mark_w = max(3, icon_size // 8)
        draw.rectangle(
            [
                cx - mark_w,
                icon_top + int(icon_size * 0.48),
                cx + mark_w,
                icon_top + int(icon_size * 1.05),
            ],
            fill=(16, 24, 40),
        )
        draw.rectangle(
            [
                cx - mark_w,
                icon_top + int(icon_size * 1.18),
                cx + mark_w,
                icon_top + int(icon_size * 1.32),
            ],
            fill=(16, 24, 40),
        )

        # Polish headline & subtitle
        title_size = max(18, int(height * 0.044))
        sub_size = max(13, int(height * 0.026))
        title_font = _load_font(title_size)
        sub_font = _load_font(sub_size)

        max_text_w = int((width - 2 * pad_x) * 0.88)
        title_lines = _wrap_text(draw, headline, title_font, max_text_w)
        sub_lines = _wrap_text(draw, subtitle, sub_font, max_text_w)

        y_cursor = icon_top + int(icon_size * 1.95)
        for line in title_lines:
            bbox = draw.textbbox((0, 0), line, font=title_font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text(((width - tw) // 2, y_cursor), line, fill=(248, 250, 252), font=title_font)
            y_cursor += th + max(8, int(title_size * 0.35))

        y_cursor += max(12, int(height * 0.025))
        for line in sub_lines:
            bbox = draw.textbbox((0, 0), line, font=sub_font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text(((width - tw) // 2, y_cursor), line, fill=(203, 213, 225), font=sub_font)
            y_cursor += th + max(6, int(sub_size * 0.3))

        rgb = np.asarray(img, dtype=np.uint8)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        bgr.setflags(write=False)
        return bgr
    except Exception:
        # Pure-NumPy high-contrast fallback if Pillow is unavailable
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (40, 24, 16)  # BGR for #101828
        bar_h = max(8, height // 54)
        frame[:bar_h, :] = (11, 158, 245)  # BGR for #F59E0B
        frame[height - bar_h :, :] = (11, 158, 245)
        frame.setflags(write=False)
        return frame


@lru_cache(maxsize=8)
def render_failsafe_slate_bytes(
    width: int = 1920,
    height: int = 1080,
    headline: str = FAILSAFE_HEADLINE_PL,
    subtitle: str = FAILSAFE_SUBTITLE_PL,
) -> bytes:
    """Return cached raw BGR24 bytes for the fail-safe slate."""
    return render_failsafe_slate_bgr(width, height, headline, subtitle).tobytes()


@lru_cache(maxsize=8)
def failsafe_slate_digest(
    width: int = 1920,
    height: int = 1080,
    headline: str = FAILSAFE_HEADLINE_PL,
    subtitle: str = FAILSAFE_SUBTITLE_PL,
) -> str:
    """Deterministic SHA-256 hex digest of the rendered fail-safe slate."""
    return hashlib.sha256(
        render_failsafe_slate_bytes(width, height, headline, subtitle)
    ).hexdigest()


def generate_silence_float32(num_samples: int, channels: int = 1) -> np.ndarray:
    """Return exact digital silence (0.0 float32)."""
    if channels == 1:
        return np.zeros((num_samples,), dtype=np.float32)
    return np.zeros((num_samples, channels), dtype=np.float32)


def generate_silence_pcm16(num_samples: int, channels: int = 1) -> bytes:
    """Return exact digital silence encoded as signed 16-bit little-endian PCM."""
    return bytes(num_samples * channels * 2)
