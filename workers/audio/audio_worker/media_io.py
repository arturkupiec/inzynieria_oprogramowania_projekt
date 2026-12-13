"""Audio I/O, resampling, duration probing, and metadata-free FFmpeg encoding."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

ANALYSIS_SAMPLE_RATE = 16000
AAC_BITRATE = "192k"
MP3_CBR_BITRATE = "320k"


def _has_binary(name: str) -> bool:
    return shutil.which(name) is not None


def _run_cmd(cmd: list[str], error_context: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{error_context}: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float audio while preserving duration accurately."""
    if orig_sr == target_sr or samples.size == 0:
        return np.asarray(samples, dtype=np.float32)

    gcd = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    resampled = resample_poly(np.asarray(samples, dtype=np.float64), up, down)
    expected_len = int(round(len(samples) * (target_sr / orig_sr)))
    if len(resampled) > expected_len:
        resampled = resampled[:expected_len]
    elif len(resampled) < expected_len:
        resampled = np.pad(resampled, (0, expected_len - len(resampled)), mode="constant")
    return resampled.astype(np.float32)


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file directly without requiring external binaries."""
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1, dtype=np.float32)
        return np.ascontiguousarray(data, dtype=np.float32), int(sr)
    except Exception:
        pass

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Nieobsługiwana głębia bitowa WAV: {sampwidth * 8} bit")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


def write_wav_mono(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write a mono 16-bit PCM WAV file (peak-clamped to [-1.0, 1.0])."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return path


def probe_audio_duration(path: Path) -> float:
    """Return audio duration in seconds using ffprobe, soundfile, or WAV fallback."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku audio: {path}")

    if _has_binary("ffprobe"):
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=duration:format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line and line.upper() != "N/A":
                    try:
                        val = float(line)
                        if math.isfinite(val) and val > 0:
                            return val
                    except ValueError:
                        continue

    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(path))
        if info.frames > 0 and info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass

    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.getnframes()
            if sr > 0:
                return float(frames) / float(sr)

    raise RuntimeError(f"Nie udało się odczytać czasu trwania pliku audio: {path.name}")


def has_audio_stream(path: Path) -> bool:
    """Check whether a media file contains at least one audio stream."""
    path = Path(path)
    if path.suffix.lower() in {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}:
        return True
    if not _has_binary("ffprobe"):
        return True
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def decode_audio_to_pcm(
    input_path: Path,
    target_sr: int | None = None,
    work_dir: Path | None = None,
) -> tuple[np.ndarray, int]:
    """Decode any supported audio/video file (MP4, MOV, MP3, WAV, ...) to mono float32 PCM."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Brak pliku wejściowego audio: {input_path}")

    # Direct WAV/FLAC/OGG read if ffmpeg is absent or input is already WAV
    if input_path.suffix.lower() == ".wav":
        samples, sr = read_wav_mono(input_path)
        if target_sr is not None and sr != target_sr:
            samples = resample_audio(samples, sr, target_sr)
            sr = target_sr
        return samples, sr

    if _has_binary("ffmpeg"):
        tmp_dir = work_dir or Path(tempfile.mkdtemp(prefix="rw_audio_dec_"))
        cleanup_tmp = work_dir is None
        wav_path = tmp_dir / f"{input_path.stem}_decoded.wav"
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(input_path),
                "-vn",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
            ]
            if target_sr is not None:
                cmd.extend(["-ar", str(int(target_sr))])
            cmd.append(str(wav_path))
            _run_cmd(cmd, f"Dekodowanie audio przez FFmpeg nie powiodło się ({input_path.name})")
            return read_wav_mono(wav_path)
        finally:
            wav_path.unlink(missing_ok=True)
            if cleanup_tmp:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    # Fallback to soundfile when ffmpeg is unavailable
    try:
        samples, sr = read_wav_mono(input_path)
        if target_sr is not None and sr != target_sr:
            samples = resample_audio(samples, sr, target_sr)
            sr = target_sr
        return samples, sr
    except Exception as exc:
        raise RuntimeError(
            f"Nie można zdekodować pliku {input_path.name} — brak narzędzia ffmpeg w środowisku"
        ) from exc


def output_audio_extension(media_format: str | None) -> str:
    """Return output audio extension: 'mp3' for MP3 tasks, 'm4a' (AAC) for video tasks."""
    fmt = (media_format or "").strip().lower().lstrip(".")
    if fmt == "mp3":
        return "mp3"
    return "m4a"


def encode_audio_output(
    samples: np.ndarray,
    sample_rate: int,
    output_path: Path,
    media_format: str | None = None,
    work_dir: Path | None = None,
) -> Path:
    """
    Encode mono float PCM to AAC 192 kb/s (.m4a) or MP3 320 kb/s CBR (.mp3)
    with ALL metadata stripped (-map_metadata -1 -fflags +bitexact).
    Falls back to WAV only if output_path ends with .wav.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower().lstrip(".") or output_audio_extension(media_format)

    if ext == "wav":
        return write_wav_mono(output_path, samples, sample_rate)

    if not _has_binary("ffmpeg"):
        raise RuntimeError(
            f"Kodowanie do formatu .{ext} wymaga zainstalowanego narzędzia ffmpeg"
        )

    tmp_dir = work_dir or Path(tempfile.mkdtemp(prefix="rw_audio_enc_"))
    cleanup_tmp = work_dir is None
    tmp_wav = tmp_dir / f"{output_path.stem}_stage.wav"
    try:
        write_wav_mono(tmp_wav, samples, sample_rate)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_wav),
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
        ]
        if ext == "mp3":
            cmd.extend(
                [
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    MP3_CBR_BITRATE,
                    "-write_xing",
                    "0",
                    "-id3v2_version",
                    "0",
                ]
            )
        else:
            # AAC 192 kb/s for video containers (MP4/MOV)
            cmd.extend(
                [
                    "-c:a",
                    "aac",
                    "-b:a",
                    AAC_BITRATE,
                    "-movflags",
                    "+faststart",
                ]
            )
        cmd.append(str(output_path))
        _run_cmd(cmd, f"Kodowanie wyjściowego audio (.{ext}) nie powiodło się")
        return output_path
    finally:
        tmp_wav.unlink(missing_ok=True)
        if cleanup_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
