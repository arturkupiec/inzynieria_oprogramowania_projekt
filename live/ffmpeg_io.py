"""FFmpeg RTSP hardware/software IO and synthetic/in-memory adapters.

All media transport uses OS pipes (stdin/stdout/pass_fds) with ZERO disk writes
to enforce NF-11 (no unencrypted source recordings on disk).
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol
from urllib.parse import parse_qs, urlparse

import numpy as np

from shared.config import get_device

DEFAULT_AUDIO_SAMPLE_RATE = 16000
DEFAULT_AUDIO_CHANNELS = 1


@lru_cache(maxsize=1)
def ffmpeg_binary() -> str | None:
    return shutil.which("ffmpeg")


@lru_cache(maxsize=1)
def _ffmpeg_encoders_output() -> str:
    binary = ffmpeg_binary()
    if not binary:
        return ""
    try:
        proc = subprocess.run(
            [binary, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout + "\n" + proc.stderr
    except Exception:
        return ""


@lru_cache(maxsize=1)
def _ffmpeg_hwaccels_output() -> str:
    binary = ffmpeg_binary()
    if not binary:
        return ""
    try:
        proc = subprocess.run(
            [binary, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout + "\n" + proc.stderr
    except Exception:
        return ""


def nvenc_available() -> bool:
    return get_device() == "cuda" and "h264_nvenc" in _ffmpeg_encoders_output()


def nvdec_available() -> bool:
    return get_device() == "cuda" and "cuda" in _ffmpeg_hwaccels_output()


def build_decoder_input_args(source_url: str, device: str | None = None) -> list[str]:
    """Build FFmpeg input args using NVDEC on CUDA when available, else CPU."""
    eff_device = device or get_device()
    args: list[str] = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-rtsp_transport",
        "tcp",
    ]
    if eff_device == "cuda" and nvdec_available():
        args.extend(["-hwaccel", "cuda"])
    args.extend(["-i", source_url])
    return args


def build_encoder_output_args(
    fps: float,
    output_rtsp_url: str,
    device: str | None = None,
) -> list[str]:
    """Build FFmpeg H.264 + AAC RTSP output args (NVENC on CUDA or libx264 on CPU)."""
    eff_device = device or get_device()
    gop = max(15, int(round(fps * 2)))
    args: list[str] = []
    if eff_device == "cuda" and nvenc_available():
        args.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-tune",
                "ll",
                "-rc",
                "vbr",
                "-b:v",
                "4500k",
                "-maxrate",
                "6000k",
                "-bufsize",
                "9000k",
                "-g",
                str(gop),
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        args.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-tune",
                "zerolatency",
                "-crf",
                "23",
                "-g",
                str(gop),
                "-pix_fmt",
                "yuv420p",
            ]
        )
    args.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            output_rtsp_url,
        ]
    )
    return args


def samples_for_frame(frame_idx: int, sample_rate: int, fps: float) -> int:
    """Compute exact PCM sample count for frame_idx without cumulative drift."""
    start = int(round(frame_idx * sample_rate / fps))
    end = int(round((frame_idx + 1) * sample_rate / fps))
    return max(1, end - start)


@dataclass(slots=True)
class RawMediaFrame:
    seq: int
    source_ts: float
    frame_bgr: np.ndarray
    audio_pcm16: bytes
    raw_bytes_in: int


class MediaSource(Protocol):
    def read(self) -> RawMediaFrame | None: ...
    def close(self) -> None: ...


class MediaSink(Protocol):
    def write(self, frame_bgr: bytes, audio_pcm16: bytes, is_failsafe: bool) -> None: ...
    def close(self) -> None: ...


def _read_exact_fd(fd: int, nbytes: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        data = os.read(fd, remaining)
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


class FFmpegRtspSource:
    """Reads RTSP video + audio via FFmpeg purely through OS pipes (zero disk files)."""

    def __init__(
        self,
        source_url: str,
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
        channels: int = DEFAULT_AUDIO_CHANNELS,
        device: str | None = None,
    ) -> None:
        binary = ffmpeg_binary()
        if not binary:
            raise RuntimeError(
                "Brak narzędzia FFmpeg w środowisku — nie można odczytać strumienia RTSP."
            )
        self.width = width
        self.height = height
        self.fps = fps
        self.sample_rate = sample_rate
        self.channels = channels
        self._frame_bytes = width * height * 3
        self._seq = 0

        audio_r, audio_w = os.pipe()
        self._audio_r: int | None = audio_r
        cmd = [
            binary,
            *build_decoder_input_args(source_url, device=device),
            "-map",
            "0:v:0",
            "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
            "-r",
            f"{fps:.3f}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
            "-map",
            "0:a:0?",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            f"pipe:{audio_w}",
        ]
        try:
            self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(audio_w,),
                bufsize=0,
            )
        except Exception:
            os.close(audio_r)
            os.close(audio_w)
            self._audio_r = None
            raise
        # Parent closes write end; FFmpeg owns audio_w
        os.close(audio_w)

    def read(self) -> RawMediaFrame | None:
        if self._proc is None or self._proc.stdout is None:
            return None
        v_fd = self._proc.stdout.fileno()
        raw_video = _read_exact_fd(v_fd, self._frame_bytes)
        if raw_video is None:
            return None

        n_samples = samples_for_frame(self._seq, self.sample_rate, self.fps)
        audio_bytes_len = n_samples * self.channels * 2
        raw_audio: bytes
        if self._audio_r is not None:
            try:
                audio_chunk = _read_exact_fd(self._audio_r, audio_bytes_len)
                raw_audio = audio_chunk if audio_chunk is not None else bytes(audio_bytes_len)
            except OSError:
                raw_audio = bytes(audio_bytes_len)
        else:
            raw_audio = bytes(audio_bytes_len)

        frame = np.frombuffer(raw_video, dtype=np.uint8).reshape(
            (self.height, self.width, 3)
        ).copy()
        ts = time.monotonic()
        seq = self._seq
        self._seq += 1
        return RawMediaFrame(
            seq=seq,
            source_ts=ts,
            frame_bgr=frame,
            audio_pcm16=raw_audio,
            raw_bytes_in=len(raw_video) + len(raw_audio),
        )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=1.0)
            except Exception:
                pass
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc = None
        if self._audio_r is not None:
            try:
                os.close(self._audio_r)
            except OSError:
                pass
            self._audio_r = None


class SyntheticRtspSource:
    """Deterministic in-memory video+audio source for offline/CI tests (T-13, T-14).

    Supports query parameters on `synthetic://...` URLs:
    - `crash_after=<N>`: raise RuntimeError after N frames
    - `stall_after=<N>`: block indefinitely after N frames (tests heartbeat timeout)
    - `slow_ms=<M>`: sleep M ms per frame (tests latency budget enforcement)
    - `realtime=0|1`: pace frame generation at `1/fps` (default 1)
    """

    def __init__(
        self,
        source_url: str,
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
        channels: int = DEFAULT_AUDIO_CHANNELS,
    ) -> None:
        parsed = urlparse(source_url)
        qs = parse_qs(parsed.query)
        self.width = width
        self.height = height
        self.fps = fps
        self.sample_rate = sample_rate
        self.channels = channels
        self._crash_after = int(qs["crash_after"][0]) if "crash_after" in qs else None
        self._stall_after = int(qs["stall_after"][0]) if "stall_after" in qs else None
        self._slow_ms = float(qs["slow_ms"][0]) if "slow_ms" in qs else 0.0
        self._realtime = qs.get("realtime", ["1"])[0] != "0"
        self._seq = 0
        self._start_ts = time.monotonic()
        self._closed = False
        # Base frame with distinct bright signature (never equals fail-safe slate!)
        self._base = np.full((height, width, 3), (220, 160, 40), dtype=np.uint8)

    def read(self) -> RawMediaFrame | None:
        if self._closed:
            return None
        if self._crash_after is not None and self._seq >= self._crash_after:
            raise RuntimeError("Symulowana awaria modułu przetwarzania strumienia.")
        if self._stall_after is not None and self._seq >= self._stall_after:
            while not self._closed:
                time.sleep(0.05)
            return None

        if self._realtime:
            target_ts = self._start_ts + (self._seq / self.fps)
            sleep_s = target_ts - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

        if self._slow_ms > 0:
            time.sleep(self._slow_ms / 1000.0)

        frame = self._base.copy()
        # Moving bright marker rectangle so consecutive frames differ
        x0 = (self._seq * 13) % max(1, self.width - 80)
        y0 = max(0, self.height // 3)
        frame[y0 : min(self.height, y0 + 80), x0 : min(self.width, x0 + 80)] = (
            60,
            230,
            230,
        )

        n_samples = samples_for_frame(self._seq, self.sample_rate, self.fps)
        t = (np.arange(n_samples, dtype=np.float32) + self._seq * n_samples) / float(
            self.sample_rate
        )
        # Audible 440 Hz tone at -12 dBFS (distinct from 0.0 fail-safe silence)
        tone = (0.25 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype(np.int16)
        raw_audio = tone.tobytes()
        seq = self._seq
        self._seq += 1
        return RawMediaFrame(
            seq=seq,
            source_ts=time.monotonic(),
            frame_bgr=frame,
            audio_pcm16=raw_audio,
            raw_bytes_in=frame.nbytes + len(raw_audio),
        )

    def close(self) -> None:
        self._closed = True


class FFmpegRtspSink:
    """Publishes BGR24 video + PCM16 audio to RTSP (MediaMTX) via FFmpeg pipes."""

    def __init__(
        self,
        output_rtsp_url: str,
        width: int = 1920,
        height: int = 1080,
        fps: float = 30.0,
        sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
        channels: int = DEFAULT_AUDIO_CHANNELS,
        device: str | None = None,
    ) -> None:
        self.output_rtsp_url = output_rtsp_url
        self.width = width
        self.height = height
        self.fps = fps
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self._proc: subprocess.Popen[bytes] | None = None
        self._audio_w: int | None = None
        self._start_process()

    def _start_process(self) -> None:
        binary = ffmpeg_binary()
        if not binary:
            raise RuntimeError(
                "Brak narzędzia FFmpeg w środowisku — nie można publikować strumienia RTSP."
            )
        audio_r, audio_w = os.pipe()
        cmd = [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-re",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.3f}",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-ar",
            str(self.sample_rate),
            "-ac",
            str(self.channels),
            "-i",
            f"pipe:{audio_r}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *build_encoder_output_args(self.fps, self.output_rtsp_url, device=self.device),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=(audio_r,),
                bufsize=0,
            )
        except Exception:
            os.close(audio_r)
            os.close(audio_w)
            raise
        os.close(audio_r)
        self._audio_w = audio_w

    def write(self, frame_bgr: bytes, audio_pcm16: bytes, is_failsafe: bool) -> None:
        del is_failsafe
        if self._proc is None or self._proc.poll() is not None:
            self.close()
            self._start_process()
        if self._proc is None or self._proc.stdin is None or self._audio_w is None:
            return
        try:
            self._proc.stdin.write(frame_bgr)
            os.write(self._audio_w, audio_pcm16)
        except (BrokenPipeError, OSError):
            # Reconnect publisher pipe cleanly on next frame without dropping fail-safe state
            self.close()

    def close(self) -> None:
        if self._audio_w is not None:
            try:
                os.close(self._audio_w)
            except OSError:
                pass
            self._audio_w = None
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=1.0)
            except Exception:
                pass
            if self._proc.stderr is not None:
                try:
                    self._proc.stderr.close()
                except Exception:
                    pass
            self._proc = None


class NullOutputSink:
    """In-memory sink for testing/dry-run without an external MediaMTX server."""

    def __init__(self) -> None:
        self.frames_written = 0
        self.failsafe_frames_written = 0
        self.last_frame_digest: str | None = None
        self.last_audio_max_abs: int = 0
        self.last_is_failsafe: bool = False

    def write(self, frame_bgr: bytes, audio_pcm16: bytes, is_failsafe: bool) -> None:
        self.frames_written += 1
        if is_failsafe:
            self.failsafe_frames_written += 1
        self.last_is_failsafe = is_failsafe
        self.last_frame_digest = hashlib.sha256(frame_bgr).hexdigest()
        if audio_pcm16:
            arr = np.frombuffer(audio_pcm16, dtype=np.int16)
            self.last_audio_max_abs = int(np.max(np.abs(arr))) if arr.size else 0
        else:
            self.last_audio_max_abs = 0

    def close(self) -> None:
        return None


def create_media_source(
    source_url: str,
    width: int,
    height: int,
    fps: float,
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
    channels: int = DEFAULT_AUDIO_CHANNELS,
) -> MediaSource:
    scheme = urlparse(source_url).scheme.lower()
    if scheme in {"synthetic", "memory"}:
        return SyntheticRtspSource(
            source_url=source_url,
            width=width,
            height=height,
            fps=fps,
            sample_rate=sample_rate,
            channels=channels,
        )
    return FFmpegRtspSource(
        source_url=source_url,
        width=width,
        height=height,
        fps=fps,
        sample_rate=sample_rate,
        channels=channels,
    )


def create_media_sink(
    output_rtsp_url: str,
    width: int,
    height: int,
    fps: float,
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
    channels: int = DEFAULT_AUDIO_CHANNELS,
) -> MediaSink:
    scheme = urlparse(output_rtsp_url).scheme.lower()
    if scheme in {"null", "memory"} or ffmpeg_binary() is None:
        return NullOutputSink()
    return FFmpegRtspSink(
        output_rtsp_url=output_rtsp_url,
        width=width,
        height=height,
        fps=fps,
        sample_rate=sample_rate,
        channels=channels,
    )
