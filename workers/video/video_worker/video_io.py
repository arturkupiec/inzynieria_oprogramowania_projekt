"""FFmpeg / ffprobe video decoding & encoding with NVDEC/NVENC + CPU fallback (WF-16, PDF 7.3).

Guarantees:
* Automatic use of NVDEC / NVENC (``h264_nvenc`` / ``hevc_nvenc``) when
  ``shared.config.get_device() == "cuda"`` and the encoder is compiled into ``ffmpeg``, with
  seamless fallback to CPU (``libx264 -crf 18 -preset medium`` / ``libx265 -crf 20 -preset medium``).
* Preserves container (``.mp4`` / ``.mov``), codec (``h264`` / ``hevc``), resolution, and FPS.
* Always strips all file metadata (``-map_metadata -1 -map_chapters -1 -fflags +bitexact``).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from shared.config import get_device
from video_worker.settings import H264_CRF, HEVC_CRF, X26X_PRESET

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoMeta:
    width: int
    height: int
    fps: float
    frame_count: int
    codec: str  # "h264" or "hevc"
    container: str  # "mp4" or "mov"
    duration_s: float


def normalize_codec(codec_name: str | None) -> str:
    c = (codec_name or "h264").strip().lower()
    if c in {"hevc", "h265", "h.265", "x265", "libx265", "hevc_nvenc", "hvc1", "hev1"}:
        return "hevc"
    return "h264"


def normalize_container(ext_or_format: str | None) -> str:
    c = (ext_or_format or "mp4").strip().lower().lstrip(".")
    if c in {"mov", "qt", "quicktime"}:
        return "mov"
    return "mp4"


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    try:
        val = float(Fraction(rate_str))
        return val if val > 0 else 0.0
    except Exception:
        try:
            val = float(rate_str)
            return val if val > 0 else 0.0
        except Exception:
            return 0.0


@lru_cache(maxsize=1)
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


@lru_cache(maxsize=1)
def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


@lru_cache(maxsize=1)
def available_ffmpeg_encoders() -> frozenset[str]:
    if not ffmpeg_available():
        return frozenset()
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        encoders: set[str] = set()
        for line in proc.stdout.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and len(parts[0]) == 6:
                encoders.add(parts[1])
        return frozenset(encoders)
    except Exception:
        return frozenset()


@lru_cache(maxsize=1)
def available_ffmpeg_hwaccels() -> frozenset[str]:
    if not ffmpeg_available():
        return frozenset()
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return frozenset(line.strip() for line in proc.stdout.splitlines()[1:] if line.strip())
    except Exception:
        return frozenset()


def select_video_encoder(
    codec: str,
    device: str | None = None,
    encoders: frozenset[str] | set[str] | None = None,
    preset: str | None = None,
) -> tuple[str, list[str]]:
    """Select FFmpeg video encoder and quality flags (NVENC on CUDA if available, else CPU)."""
    norm = normalize_codec(codec)
    dev = (device or get_device()).strip().lower()
    avail = encoders if encoders is not None else available_ffmpeg_encoders()
    x26x_preset = (preset or X26X_PRESET).strip() or X26X_PRESET

    if dev == "cuda":
        if norm == "hevc" and "hevc_nvenc" in avail:
            return "hevc_nvenc", [
                "-c:v",
                "hevc_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                str(HEVC_CRF),
                "-b:v",
                "0",
                "-tag:v",
                "hvc1",
            ]
        if norm == "h264" and "h264_nvenc" in avail:
            return "h264_nvenc", [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                str(H264_CRF),
                "-b:v",
                "0",
            ]

    if norm == "hevc":
        return "libx265", [
            "-c:v",
            "libx265",
            "-crf",
            str(HEVC_CRF),
            "-preset",
            x26x_preset,
            "-tag:v",
            "hvc1",
        ]
    return "libx264", [
        "-c:v",
        "libx264",
        "-crf",
        str(H264_CRF),
        "-preset",
        x26x_preset,
    ]


def build_encode_command(
    output_path: Path | str,
    width: int,
    height: int,
    fps: float,
    codec: str = "h264",
    container: str = "mp4",
    audio_path: Path | str | None = None,
    device: str | None = None,
    encoders: frozenset[str] | set[str] | None = None,
    preset: str | None = None,
) -> list[str]:
    """Build the FFmpeg command to encode raw BGR24 frames from stdin into ``output_path``."""
    out = Path(output_path)
    cont = normalize_container(container or out.suffix)
    _, enc_args = select_video_encoder(codec=codec, device=device, encoders=encoders, preset=preset)

    fps_str = f"{fps:.6f}".rstrip("0").rstrip(".") if fps > 0 else "25"
    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{int(width)}x{int(height)}",
        "-r",
        fps_str,
        "-i",
        "pipe:0",
    ]

    has_audio = bool(audio_path and str(audio_path).strip())
    if has_audio:
        cmd += ["-i", str(audio_path)]

    cmd += ["-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0?"]

    cmd += enc_args
    cmd += ["-pix_fmt", "yuv420p", "-r", fps_str]

    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-an"]

    # WF-16: strictly strip ALL metadata (GPS, device model, author, chapters, encoder tags)
    cmd += [
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
    ]
    if has_audio:
        cmd += ["-flags:a", "+bitexact"]

    cmd += ["-movflags", "+faststart", "-f", cont, str(out)]
    return cmd


def probe_video(path: Path | str, fallback_codec: str = "h264", fallback_container: str | None = None) -> VideoMeta:
    """Inspect video stream parameters via ``ffprobe``, with OpenCV fallback."""
    p = Path(path)
    cont = normalize_container(fallback_container or p.suffix or "mp4")

    if ffprobe_available():
        try:
            proc = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
                    "-of",
                    "json",
                    str(p),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            data = json.loads(proc.stdout)
            streams = data.get("streams") or []
            if streams:
                s = streams[0]
                width = int(s.get("width") or 0)
                height = int(s.get("height") or 0)
                fps = _parse_fps(s.get("avg_frame_rate")) or _parse_fps(s.get("r_frame_rate")) or 25.0
                codec = normalize_codec(s.get("codec_name") or fallback_codec)
                duration = float(
                    s.get("duration") or (data.get("format") or {}).get("duration") or 0.0
                )
                nb_raw = s.get("nb_frames")
                if nb_raw and str(nb_raw).isdigit():
                    frame_count = int(nb_raw)
                elif duration > 0 and fps > 0:
                    frame_count = int(round(duration * fps))
                else:
                    frame_count = 0
                if width > 0 and height > 0:
                    return VideoMeta(width, height, fps, frame_count, codec, cont, duration)
        except Exception as exc:
            logger.warning("ffprobe failed for %s (%s); falling back to OpenCV.", p, exc)

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Nie można otworzyć pliku wideo: {p.name}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or not np.isfinite(fps):
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if frame_count > 0 and fps > 0 else 0.0
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).lower()
        codec = normalize_codec(fourcc if fourcc.strip("\x00") else fallback_codec)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Nieprawidłowe wymiary strumienia wideo: {p.name}")
        return VideoMeta(width, height, fps, frame_count, codec, cont, duration)
    finally:
        cap.release()


def iter_video_frames(
    path: Path | str,
    meta: VideoMeta | None = None,
    device: str | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_idx, frame_bgr)`` sequentially using FFmpeg (NVDEC if CUDA) or OpenCV."""
    p = Path(path)
    meta = meta or probe_video(p)
    dev = (device or get_device()).strip().lower()

    if ffmpeg_available():
        frame_bytes = meta.width * meta.height * 3
        use_hw = dev == "cuda" and "cuda" in available_ffmpeg_hwaccels()
        attempts = [True, False] if use_hw else [False]
        for hw in attempts:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
            if hw:
                cmd += ["-hwaccel", "cuda"]
            cmd += [
                "-i",
                str(p),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-vsync",
                "0",
                "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            yielded = 0
            try:
                assert proc.stdout is not None
                while True:
                    buf = proc.stdout.read(frame_bytes)
                    if not buf:
                        break
                    if len(buf) < frame_bytes:
                        break
                    frame = np.frombuffer(buf, dtype=np.uint8).reshape((meta.height, meta.width, 3)).copy()
                    yield yielded, frame
                    yielded += 1
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
                stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                if proc.stderr is not None:
                    proc.stderr.close()
                rc = proc.wait()
            if yielded > 0 or rc == 0:
                return
            if hw:
                logger.warning("NVDEC decode failed (%s); falling back to CPU decode.", stderr_out.strip())
                continue
            raise RuntimeError(f"Błąd dekodowania wideo przez FFmpeg: {stderr_out.strip()}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Nie można otworzyć pliku wideo: {p.name}")
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


class VideoWriterPipe:
    """Context-managed streaming video writer backed by FFmpeg (with OpenCV fallback)."""

    def __init__(
        self,
        output_path: Path | str,
        width: int,
        height: int,
        fps: float,
        codec: str = "h264",
        container: str = "mp4",
        audio_path: Path | str | None = None,
        device: str | None = None,
        preset: str | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.codec = normalize_codec(codec)
        self.container = normalize_container(container or self.output_path.suffix)
        self.audio_path = audio_path
        self.device = device or get_device()
        self.preset = preset

        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.frames_written = 0

    def __enter__(self) -> "VideoWriterPipe":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if ffmpeg_available():
            cmd = build_encode_command(
                output_path=self.output_path,
                width=self.width,
                height=self.height,
                fps=self.fps,
                codec=self.codec,
                container=self.container,
                audio_path=self.audio_path,
                device=self.device,
                preset=self.preset,
            )
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            return self

        fourcc_code = "avc1" if self.codec == "h264" else "hvc1"
        writer = cv2.VideoWriter(
            str(self.output_path),
            cv2.VideoWriter_fourcc(*fourcc_code),
            self.fps,
            (self.width, self.height),
        )
        if not writer.isOpened():
            writer = cv2.VideoWriter(
                str(self.output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )
        if not writer.isOpened():
            raise RuntimeError(f"Nie można utworzyć strumienia wyjściowego wideo: {self.output_path.name}")
        self._cv_writer = writer
        return self

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if frame_bgr.dtype != np.uint8:
            frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)
        self.frames_written += 1

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            stderr_txt = ""
            if self._proc.stderr is not None:
                try:
                    stderr_txt = self._proc.stderr.read().decode("utf-8", errors="ignore")
                    self._proc.stderr.close()
                except Exception:
                    pass
            rc = self._proc.wait()
            self._proc = None
            if exc_type is None and rc != 0:
                raise RuntimeError(f"Błąd kodowania wideo przez FFmpeg (kod {rc}): {stderr_txt.strip()}")
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None
