"""Tests for PL/EU plate/text detection, face embedding extraction errors, and FFmpeg NVENC/CPU commands."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from video_worker.detectors.faces import FaceDetection
from video_worker.detectors.text_plates import (
    TextAndPlateDetector,
    detect_plate_candidates_cv,
    detect_text_regions_cv,
    looks_like_eu_plate_text,
)
from video_worker.tasks import run_extract_face_embeddings
from video_worker.video_io import build_encode_command, select_video_encoder


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("WA 12345", True),
        ("KR 4AB21", True),
        ("DW8X123", True),
        ("PO 9999A", True),
        ("B-AB 1234", True),
        ("AB-123-CD", True),
        ("SKLEP", False),
        ("1234567", False),
        ("WYJSCIE", False),
        ("AB", False),
    ],
)
def test_eu_polish_license_plate_text_matcher(text: str, expected: bool) -> None:
    assert looks_like_eu_plate_text(text) is expected


def test_cv_plate_localizer_detects_synthetic_pl_eu_plate() -> None:
    frame = np.full((480, 640, 3), 70, dtype=np.uint8)
    # Draw dark car bumper area
    cv2.rectangle(frame, (120, 220), (520, 390), (45, 45, 50), -1)
    # Draw PL/EU plate (220x48, aspect ~4.58) with blue EU band + white plate + dark text
    px, py, pw, ph = 210, 290, 220, 48
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), (245, 245, 245), -1)
    cv2.rectangle(frame, (px, py), (px + 28, py + ph), (185, 65, 20), -1)  # BGR blue EU band
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), (25, 25, 25), 2)
    cv2.putText(
        frame,
        "WA 12345",
        (px + 36, py + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (15, 15, 15),
        3,
        cv2.LINE_AA,
    )

    plates = detect_plate_candidates_cv(frame)
    assert len(plates) >= 1
    # Ensure at least one detected box strongly overlaps the drawn plate
    best_overlap = 0.0
    for d in plates:
        ix1, iy1 = max(d.x, px), max(d.y, py)
        ix2, iy2 = min(d.x + d.w, px + pw), min(d.y + d.h, py + ph)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        best_overlap = max(best_overlap, inter / (pw * ph))
    assert best_overlap >= 0.5


def test_cv_text_fallback_detects_scene_sign() -> None:
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    cv2.rectangle(frame, (80, 60), (420, 130), (240, 240, 240), -1)
    cv2.putText(
        frame,
        "UL. MICKIEWICZA 14",
        (95, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    texts = detect_text_regions_cv(frame)
    assert len(texts) >= 1

    det = TextAndPlateDetector(ocr_backend="opencv")
    plates, text_boxes = det.detect(frame)
    assert len(plates) + len(text_boxes) >= 1


class _FixedFaceCountDetector:
    def __init__(self, count: int) -> None:
        self.count = count

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        return [FaceDetection(10 + i * 40, 10, 30, 30, 0.9) for i in range(self.count)]


def test_extract_face_embeddings_enforces_exactly_one_face(tmp_path: Path) -> None:
    img_path = tmp_path / "reporter.png"
    img = np.full((128, 128, 3), 150, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)

    # 0 faces -> raises ValueError
    with pytest.raises(ValueError, match="nie wykryto żadnej twarzy"):
        run_extract_face_embeddings([str(img_path)], face_detector=_FixedFaceCountDetector(0))

    # 2 faces -> raises ValueError
    with pytest.raises(ValueError, match="wykryto 2 twarzy"):
        run_extract_face_embeddings([str(img_path)], face_detector=_FixedFaceCountDetector(2))

    # Exactly 1 face -> returns 512-dim normalized vector
    embs = run_extract_face_embeddings([str(img_path)], face_detector=_FixedFaceCountDetector(1))
    assert len(embs) == 1
    assert len(embs[0]) == 512


def test_ffmpeg_encoder_selection_nvenc_and_cpu_fallback() -> None:
    # CUDA + NVENC present
    name, args = select_video_encoder("h264", device="cuda", encoders={"h264_nvenc", "hevc_nvenc"})
    assert name == "h264_nvenc" and "h264_nvenc" in args

    name_hevc, args_hevc = select_video_encoder("hevc", device="cuda", encoders={"h264_nvenc", "hevc_nvenc"})
    assert name_hevc == "hevc_nvenc" and "hevc_nvenc" in args_hevc

    # CUDA requested, but NVENC absent -> graceful CPU fallback
    fb_h264, fb_args = select_video_encoder("h264", device="cuda", encoders={"libx264", "libx265"})
    assert fb_h264 == "libx264"
    assert "-crf" in fb_args and "18" in fb_args and "medium" in fb_args

    fb_hevc, fb_hevc_args = select_video_encoder("hevc", device="cpu", encoders={"libx264", "libx265"})
    assert fb_hevc == "libx265"
    assert "-crf" in fb_hevc_args and "20" in fb_hevc_args and "medium" in fb_hevc_args


def test_ffmpeg_command_strips_metadata_and_preserves_container_codec_fps() -> None:
    cmd_mp4 = build_encode_command(
        output_path="/tmp/out.mp4",
        width=1920,
        height=1080,
        fps=30.0,
        codec="h264",
        container="mp4",
        audio_path="/tmp/audio.m4a",
        device="cpu",
        encoders={"libx264"},
    )
    assert "-map_metadata" in cmd_mp4
    assert cmd_mp4[cmd_mp4.index("-map_metadata") + 1] == "-1"
    assert "-fflags" in cmd_mp4 and "+bitexact" in cmd_mp4
    assert "-f" in cmd_mp4 and "mp4" in cmd_mp4
    assert "1920x1080" in cmd_mp4 and "30" in cmd_mp4
    assert "-c:a" in cmd_mp4 and "aac" in cmd_mp4

    cmd_mov = build_encode_command(
        output_path="/tmp/out.mov",
        width=1280,
        height=720,
        fps=25.0,
        codec="hevc",
        container="mov",
        audio_path=None,
        device="cpu",
        encoders={"libx265"},
    )
    assert "-f" in cmd_mov and "mov" in cmd_mov
    assert "-an" in cmd_mov
    assert "-map_metadata" in cmd_mov and "-1" in cmd_mov
