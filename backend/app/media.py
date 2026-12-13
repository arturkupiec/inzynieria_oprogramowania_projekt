"""Content-based media validation (MP4/MOV/MP3) and streaming AES-256-GCM encryption.

Strictly inspects binary file content (magic bytes, ISO BMFF boxes, MPEG-1 Layer III frames,
and optionally ffprobe via stdin pipe) — NEVER trusts filename extensions (WF-07, NF-11).
"""

from __future__ import annotations

import io
import json
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from shared.crypto import CHUNK_SIZE, encrypt_stream_to_file, iter_decrypted_chunks, secure_delete_file

MAX_DURATION_S = 1800.0  # 30 minutes
MIN_VIDEO_WIDTH = 1280
MAX_VIDEO_WIDTH = 3840
MIN_VIDEO_HEIGHT = 720
MAX_VIDEO_HEIGHT = 2160
MAX_VIDEO_FPS = 60.05  # tiny float tolerance for 60000/1000
MAX_MOOV_BUFFER_BYTES = 64 * 1024 * 1024  # 64 MiB cap on metadata box buffering

# MPEG-1 Layer III bitrate table (kbps) indexed by 4-bit bitrate_index
_MPEG1_L3_BITRATES = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0
]
# MPEG-1 sample rate table (Hz) indexed by 2-bit sr_index
_MPEG1_SAMPLE_RATES = [44100, 48000, 32000, 0]

_MP4_BRANDS = {
    b"isom", b"iso2", b"iso3", b"iso4", b"iso5", b"iso6",
    b"mp41", b"mp42", b"avc1", b"hvc1", b"hev1", b"M4V ", b"M4A ", b"dash", b"mp4 ",
}
_MOV_BRANDS = {b"qt  "}
_VIDEO_H264_FOURCCS = {b"avc1", b"avc2", b"avc3", b"avc4"}
_VIDEO_HEVC_FOURCCS = {b"hvc1", b"hev1"}
_AUDIO_AAC_FOURCCS = {b"mp4a"}


class MediaValidationError(Exception):
    """Raised when uploaded media violates format, codec, resolution, FPS, or duration rules."""


@dataclass
class MediaInfo:
    media_format: str  # "mp4" | "mov" | "mp3"
    video_codec: str | None  # "h264" | "hevc" | None
    audio_codec: str | None  # "aac" | "mp3" | None
    width: int | None
    height: int | None
    fps: float | None
    duration_s: float
    sha256: str = ""
    bytes_in: int = 0


def media_content_type(media_format: str | None) -> str:
    if media_format == "mp4":
        return "video/mp4"
    if media_format == "mov":
        return "video/quicktime"
    if media_format == "mp3":
        return "audio/mpeg"
    return "application/octet-stream"


def _is_isobmff_magic(head: bytes) -> bool:
    if len(head) < 12:
        return False
    box_size = struct.unpack(">I", head[0:4])[0]
    box_type = head[4:8]
    if box_type not in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
        return False
    if box_size != 0 and box_size != 1 and box_size < 8:
        return False
    return True


def _parse_mpeg1_l3_header(buf: bytes, pos: int) -> tuple[int, int, int] | None:
    """Return (frame_len, sample_rate, bitrate_kbps) if buf[pos:pos+4] is a valid MPEG-1 Layer III header."""
    if pos + 4 > len(buf):
        return None
    b0, b1, b2, _b3 = buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    version_bits = (b1 >> 3) & 0x03  # 3 == MPEG-1
    layer_bits = (b1 >> 1) & 0x03  # 1 == Layer III
    if version_bits != 3 or layer_bits != 1:
        return None
    bitrate_idx = (b2 >> 4) & 0x0F
    sr_idx = (b2 >> 2) & 0x03
    padding = (b2 >> 1) & 0x01
    bitrate_kbps = _MPEG1_L3_BITRATES[bitrate_idx]
    sample_rate = _MPEG1_SAMPLE_RATES[sr_idx]
    if bitrate_kbps == 0 or sample_rate == 0:
        return None
    frame_len = (144000 * bitrate_kbps) // sample_rate + padding
    if frame_len < 24:
        return None
    return frame_len, sample_rate, bitrate_kbps


def _is_mp3_magic(head: bytes) -> bool:
    if len(head) < 4:
        return False
    if head[:3] == b"ID3" and len(head) >= 10:
        # Syncsafe ID3v2 size check
        if all((b & 0x80) == 0 for b in head[6:10]):
            return True
    # Check for MPEG-1 Layer III frame sync within first 4096 bytes
    scan_limit = min(len(head) - 4, 4096)
    for idx in range(max(0, scan_limit)):
        if head[idx] == 0xFF and _parse_mpeg1_l3_header(head, idx) is not None:
            return True
    return False


class _StreamingIsobmffInspector:
    """Inspects top-level ISO BMFF boxes on the fly without buffering mdat payloads in RAM."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._state = "header"  # "header" | "capture" | "skip"
        self._current_type = b""
        self._remaining = 0
        self._capture_buf = bytearray()
        self.ftyp_payload: bytes | None = None
        self.moov_payload: bytes | None = None
        self.saw_mdat = False
        self.corrupt = False
        self.total_bytes = 0

    def feed(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if self.corrupt:
            return
        view = memoryview(chunk)
        offset = 0
        n = len(chunk)

        while offset < n:
            if self._state == "skip":
                if self._remaining == -1:
                    # Box extends to EOF
                    return
                take = min(self._remaining, n - offset)
                self._remaining -= take
                offset += take
                if self._remaining == 0:
                    self._state = "header"
            elif self._state == "capture":
                if self._remaining == -1:
                    take = n - offset
                else:
                    take = min(self._remaining, n - offset)
                if len(self._capture_buf) + take > MAX_MOOV_BUFFER_BYTES:
                    self.corrupt = True
                    return
                self._capture_buf.extend(view[offset : offset + take])
                offset += take
                if self._remaining != -1:
                    self._remaining -= take
                    if self._remaining == 0:
                        self._finish_capture()
                        self._state = "header"
            else:  # "header"
                need = 8 - len(self._buf)
                take = min(need, n - offset)
                self._buf.extend(view[offset : offset + take])
                offset += take
                if len(self._buf) < 8:
                    return
                size32, box_type = struct.unpack(">I4s", self._buf[:8])
                if size32 == 1:
                    # 64-bit extended size needs 16 bytes header
                    need16 = 16 - len(self._buf)
                    if need16 > 0:
                        take16 = min(need16, n - offset)
                        self._buf.extend(view[offset : offset + take16])
                        offset += take16
                        if len(self._buf) < 16:
                            return
                    size64 = struct.unpack(">Q", self._buf[8:16])[0]
                    if size64 < 16:
                        self.corrupt = True
                        return
                    payload_len = size64 - 16
                elif size32 == 0:
                    payload_len = -1  # extends to EOF
                elif size32 < 8:
                    self.corrupt = True
                    return
                else:
                    payload_len = size32 - 8

                self._buf.clear()
                self._current_type = box_type
                if box_type == b"mdat":
                    self.saw_mdat = True
                if box_type in (b"ftyp", b"moov"):
                    self._capture_buf.clear()
                    self._remaining = payload_len
                    if payload_len == 0:
                        self._finish_capture()
                        self._state = "header"
                    else:
                        self._state = "capture"
                else:
                    self._remaining = payload_len
                    if payload_len == 0:
                        self._state = "header"
                    else:
                        self._state = "skip"

    def _finish_capture(self) -> None:
        if self._current_type == b"ftyp" and self.ftyp_payload is None:
            self.ftyp_payload = bytes(self._capture_buf)
        elif self._current_type == b"moov" and self.moov_payload is None:
            self.moov_payload = bytes(self._capture_buf)
        self._capture_buf.clear()

    def finalize(self) -> None:
        if self._state == "capture" and self._remaining == -1:
            self._finish_capture()
        elif self._state in ("capture", "skip") and self._remaining > 0:
            # Truncated top-level box
            self.corrupt = True


def _iter_child_boxes(data: bytes, start: int = 0, end: int | None = None):
    pos = start
    limit = len(data) if end is None else end
    while pos + 8 <= limit:
        size32, box_type = struct.unpack(">I4s", data[pos : pos + 8])
        if size32 == 1:
            if pos + 16 > limit:
                break
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header_len = 16
        elif size32 == 0:
            size = limit - pos
            header_len = 8
        else:
            size = size32
            header_len = 8
        if size < header_len or pos + size > limit:
            break
        yield box_type, pos + header_len, pos + size
        pos += size


def _parse_moov(ftyp: bytes | None, moov: bytes) -> MediaInfo:
    # Determine mp4 vs mov from ftyp brands
    media_format = "mp4"
    if ftyp and len(ftyp) >= 8:
        major = ftyp[0:4]
        compat = {ftyp[i : i + 4] for i in range(8, len(ftyp) - 3, 4)}
        all_brands = {major} | compat
        if major in _MOV_BRANDS or (all_brands & _MOV_BRANDS and not (all_brands & _MP4_BRANDS)):
            media_format = "mov"
        elif all_brands & _MP4_BRANDS:
            media_format = "mp4"
        else:
            raise MediaValidationError(
                "Nieobsługiwany typ kontenera ISO BMFF. Wymagany format MP4 lub MOV."
            )
    elif ftyp is None:
        # Legacy QuickTime MOV files may omit ftyp and start with moov/wide/mdat
        media_format = "mov"

    mvhd_duration_s: float | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    video_duration_s: float | None = None
    unsupported_video_fourcc: str | None = None
    unsupported_audio_fourcc: str | None = None

    for btype, bstart, bend in _iter_child_boxes(moov):
        if btype == b"mvhd" and bend - bstart >= 20:
            version = moov[bstart]
            if version == 0 and bend - bstart >= 20:
                timescale, duration = struct.unpack(">II", moov[bstart + 12 : bstart + 20])
                if timescale > 0:
                    mvhd_duration_s = duration / timescale
            elif version == 1 and bend - bstart >= 32:
                timescale, duration = struct.unpack(">IQ", moov[bstart + 20 : bstart + 32])
                if timescale > 0:
                    mvhd_duration_s = duration / timescale
        elif btype == b"trak":
            tk_width: int | None = None
            tk_height: int | None = None
            handler_type: bytes | None = None
            mdhd_timescale: int = 0
            mdhd_duration: int = 0
            stsd_fourcc: bytes | None = None
            stsd_width: int | None = None
            stsd_height: int | None = None
            stts_samples: int = 0
            stts_delta_total: int = 0

            for ttype, tstart, tend in _iter_child_boxes(moov, bstart, bend):
                if ttype == b"tkhd" and tend - tstart >= 84:
                    ver = moov[tstart]
                    w_off = tstart + (76 if ver == 0 else 88)
                    if w_off + 8 <= tend:
                        w_fixed, h_fixed = struct.unpack(">II", moov[w_off : w_off + 8])
                        tk_width = w_fixed >> 16
                        tk_height = h_fixed >> 16
                elif ttype == b"mdia":
                    for mtype, mstart, mend in _iter_child_boxes(moov, tstart, tend):
                        if mtype == b"mdhd" and mend - mstart >= 20:
                            ver = moov[mstart]
                            if ver == 0 and mend - mstart >= 20:
                                mdhd_timescale, mdhd_duration = struct.unpack(
                                    ">II", moov[mstart + 12 : mstart + 20]
                                )
                            elif ver == 1 and mend - mstart >= 32:
                                mdhd_timescale, mdhd_duration = struct.unpack(
                                    ">IQ", moov[mstart + 20 : mstart + 32]
                                )
                        elif mtype == b"hdlr" and mend - mstart >= 12:
                            handler_type = moov[mstart + 8 : mstart + 12]
                        elif mtype == b"minf":
                            for itype, istart, iend in _iter_child_boxes(moov, mstart, mend):
                                if itype == b"stbl":
                                    for stype, sstart, send in _iter_child_boxes(
                                        moov, istart, iend
                                    ):
                                        if stype == b"stsd" and send - sstart >= 16:
                                            # FullBox(4) + entry_count(4) + SampleEntry(size4 + fourcc4)
                                            entry_start = sstart + 8
                                            if entry_start + 8 <= send:
                                                stsd_fourcc = moov[
                                                    entry_start + 4 : entry_start + 8
                                                ]
                                                # VisualSampleEntry: 8 header + 6 reserved + 2 data_ref_idx + 16 predef/res = 32 -> width(2), height(2)
                                                if entry_start + 36 <= send:
                                                    sw, sh = struct.unpack(
                                                        ">HH",
                                                        moov[entry_start + 32 : entry_start + 36],
                                                    )
                                                    if sw > 0 and sh > 0:
                                                        stsd_width, stsd_height = sw, sh
                                        elif stype == b"stts" and send - sstart >= 8:
                                            entry_count = struct.unpack(
                                                ">I", moov[sstart + 4 : sstart + 8]
                                            )[0]
                                            epos = sstart + 8
                                            for _ in range(min(entry_count, 100000)):
                                                if epos + 8 > send:
                                                    break
                                                sc, sd = struct.unpack(">II", moov[epos : epos + 8])
                                                stts_samples += sc
                                                stts_delta_total += sc * sd
                                                epos += 8

            if handler_type == b"vide":
                if stsd_fourcc in _VIDEO_H264_FOURCCS:
                    video_codec = "h264"
                elif stsd_fourcc in _VIDEO_HEVC_FOURCCS:
                    video_codec = "hevc"
                elif stsd_fourcc is not None:
                    unsupported_video_fourcc = stsd_fourcc.decode("ascii", errors="replace")

                width = stsd_width or tk_width
                height = stsd_height or tk_height

                if mdhd_timescale > 0 and mdhd_duration > 0:
                    video_duration_s = mdhd_duration / mdhd_timescale
                if stts_samples > 0 and stts_delta_total > 0 and mdhd_timescale > 0:
                    fps = (stts_samples * mdhd_timescale) / stts_delta_total
                elif stts_samples > 0 and video_duration_s and video_duration_s > 0:
                    fps = stts_samples / video_duration_s
            elif handler_type == b"soun":
                if stsd_fourcc in _AUDIO_AAC_FOURCCS:
                    audio_codec = "aac"
                elif stsd_fourcc is not None:
                    unsupported_audio_fourcc = stsd_fourcc.decode("ascii", errors="replace")

    if unsupported_video_fourcc and video_codec is None:
        raise MediaValidationError(
            f"Nieobsługiwany kodek wideo ({unsupported_video_fourcc}). Wymagany jest kodek H.264 lub H.265."
        )
    if unsupported_audio_fourcc and audio_codec is None:
        raise MediaValidationError(
            f"Nieobsługiwany kodek dźwięku ({unsupported_audio_fourcc}). Dla plików MP4 i MOV wymagany jest dźwięk AAC."
        )

    duration_s = video_duration_s or mvhd_duration_s or 0.0
    return MediaInfo(
        media_format=media_format,
        video_codec=video_codec,
        audio_codec=audio_codec,
        width=width,
        height=height,
        fps=round(fps, 3) if fps is not None else None,
        duration_s=duration_s,
    )


class _StreamingMp3Inspector:
    """Streaming MPEG-1 Layer III validator and duration calculator."""

    def __init__(self) -> None:
        self._carry = bytearray()
        self._id3_remaining = 0
        self._checked_id3 = False
        self.valid_frames = 0
        self.total_duration_s = 0.0
        self.total_bytes = 0
        self.sample_rate = 0
        self.corrupt_non_audio_bytes = 0

    def feed(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        data = chunk
        if not self._checked_id3:
            self._carry.extend(data)
            if len(self._carry) < 10:
                return
            self._checked_id3 = True
            if self._carry[:3] == b"ID3" and all((b & 0x80) == 0 for b in self._carry[6:10]):
                tag_size = (
                    ((self._carry[6] & 0x7F) << 21)
                    | ((self._carry[7] & 0x7F) << 14)
                    | ((self._carry[8] & 0x7F) << 7)
                    | (self._carry[9] & 0x7F)
                )
                total_id3 = 10 + tag_size
                if len(self._carry) >= total_id3:
                    del self._carry[:total_id3]
                else:
                    self._id3_remaining = total_id3 - len(self._carry)
                    self._carry.clear()
                    return
        else:
            if self._id3_remaining > 0:
                if len(data) <= self._id3_remaining:
                    self._id3_remaining -= len(data)
                    return
                data = data[self._id3_remaining :]
                self._id3_remaining = 0
            self._carry.extend(data)

        pos = 0
        buf = self._carry
        buf_len = len(buf)
        while pos + 4 <= buf_len:
            # Skip trailing ID3v1 tag ("TAG" 128 bytes at EOF)
            if buf[pos : pos + 3] == b"TAG" and buf_len - pos <= 128:
                pos = buf_len
                break
            parsed = _parse_mpeg1_l3_header(buf, pos)
            if parsed is not None:
                frame_len, sample_rate, _bitrate = parsed
                if pos + frame_len > buf_len:
                    # Wait for more bytes in next chunk
                    break
                self.valid_frames += 1
                self.sample_rate = sample_rate
                self.total_duration_s += 1152.0 / sample_rate
                pos += frame_len
            else:
                self.corrupt_non_audio_bytes += 1
                pos += 1

        if pos > 0:
            del self._carry[:pos]


def _ffprobe_from_encrypted_pipe(
    enc_path: Path, dek: bytes, base_nonce: bytes, task_id: str
) -> MediaInfo | None:
    """Optional ffprobe inspection over stdin pipe without ever writing plaintext to disk."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-i",
        "pipe:0",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdin is not None
        for chunk in iter_decrypted_chunks(enc_path, dek, base_nonce, task_id):
            try:
                proc.stdin.write(chunk)
            except BrokenPipeError:
                break
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stdout, _stderr = proc.communicate(timeout=30)
    except Exception:
        proc.kill()
        proc.wait()
        return None

    if proc.returncode != 0 or not stdout:
        return None
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except Exception:
        return None

    fmt = payload.get("format", {})
    fmt_names = set(str(fmt.get("format_name", "")).split(","))
    streams = payload.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if "mp3" in fmt_names and v_stream is None:
        media_format = "mp3"
    elif "mov" in fmt_names or "mp4" in fmt_names:
        major_brand = str(fmt.get("tags", {}).get("major_brand", "")).strip()
        media_format = "mov" if major_brand == "qt" else "mp4"
    else:
        return None

    duration_s = float(fmt.get("duration") or 0.0)
    video_codec = v_stream.get("codec_name") if v_stream else None
    audio_codec = a_stream.get("codec_name") if a_stream else None
    width = int(v_stream["width"]) if v_stream and v_stream.get("width") else None
    height = int(v_stream["height"]) if v_stream and v_stream.get("height") else None
    fps: float | None = None
    if v_stream:
        rate_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "0/1"
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            if float(den) > 0:
                fps = round(float(num) / float(den), 3)
        if duration_s <= 0 and v_stream.get("duration"):
            duration_s = float(v_stream["duration"])

    return MediaInfo(
        media_format=media_format,
        video_codec=video_codec,
        audio_codec=audio_codec,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
    )


def _validate_media_constraints(info: MediaInfo) -> MediaInfo:
    if info.media_format in ("mp4", "mov"):
        if not info.video_codec:
            raise MediaValidationError(
                "Plik wideo nie zawiera poprawnej ścieżki wideo (wymagany kodek H.264 lub H.265)."
            )
        if info.video_codec not in ("h264", "hevc"):
            raise MediaValidationError(
                f"Nieobsługiwany kodek wideo ({info.video_codec}). Wymagany jest kodek H.264 lub H.265."
            )
        if info.audio_codec is not None and info.audio_codec != "aac":
            raise MediaValidationError(
                f"Nieobsługiwany kodek dźwięku ({info.audio_codec}). Dla plików MP4/MOV wymagany jest dźwięk AAC."
            )
        if info.width is None or info.height is None:
            raise MediaValidationError("Nie udało się odczytać rozdzielczości materiału wideo.")
        if not (
            MIN_VIDEO_WIDTH <= info.width <= MAX_VIDEO_WIDTH
            and MIN_VIDEO_HEIGHT <= info.height <= MAX_VIDEO_HEIGHT
        ):
            raise MediaValidationError(
                f"Nieprawidłowa rozdzielczość wideo ({info.width}×{info.height}). "
                "Wymagany zakres to od 1280×720 (720p) do 3840×2160 (4K)."
            )
        if info.fps is None or info.fps <= 0:
            raise MediaValidationError("Nie udało się odczytać liczby klatek na sekundę (FPS).")
        if info.fps > MAX_VIDEO_FPS:
            raise MediaValidationError(
                f"Zbyt wysoka liczba klatek na sekundę ({info.fps:.1f} kl./s). Maksymalnie 60 kl./s."
            )
        if info.duration_s <= 0:
            raise MediaValidationError("Nieprawidłowy czas trwania pliku wideo (0 s).")
        if info.duration_s > MAX_DURATION_S:
            raise MediaValidationError(
                f"Czas trwania materiału ({info.duration_s:.0f} s) przekracza dopuszczalny limit 30 minut (1800 s)."
            )
        return info

    if info.media_format == "mp3":
        if info.duration_s <= 0:
            raise MediaValidationError("Plik MP3 jest uszkodzony lub nie zawiera poprawnych ramek audio.")
        if info.duration_s > MAX_DURATION_S:
            raise MediaValidationError(
                f"Czas trwania pliku MP3 ({info.duration_s:.0f} s) przekracza dopuszczalny limit 30 minut (1800 s)."
            )
        return info

    raise MediaValidationError(
        "Nieobsługiwany format pliku. Akceptowane są wyłącznie pliki MP4, MOV oraz MP3."
    )


class _PrefixedInspectingStream:
    """File-like stream that yields a pre-read head chunk first and tees every read to an inspector."""

    def __init__(self, first_chunk: bytes, underlying: BinaryIO, inspector) -> None:
        self._first: bytes | None = first_chunk
        self._underlying = underlying
        self._inspector = inspector

    def read(self, size: int = -1) -> bytes:
        if self._first is not None:
            data = self._first
            self._first = None
            self._inspector.feed(data)
            return data
        data = self._underlying.read(size if size > 0 else CHUNK_SIZE)
        if data:
            self._inspector.feed(data)
        return data


def validate_and_encrypt_upload(
    file_obj: BinaryIO,
    dest_path: Path,
    dek: bytes,
    base_nonce: bytes,
    task_id: str,
) -> MediaInfo:
    """
    Validate uploaded media by binary content while streaming AES-256-GCM directly to dest_path.
    Never writes plaintext original bytes to disk (NF-11).
    """
    first_chunk = file_obj.read(CHUNK_SIZE)
    if not first_chunk:
        raise MediaValidationError("Przesłany plik jest pusty.")

    if _is_isobmff_magic(first_chunk):
        candidate = "isobmff"
        inspector = _StreamingIsobmffInspector()
    elif _is_mp3_magic(first_chunk):
        candidate = "mp3"
        inspector = _StreamingMp3Inspector()
    else:
        raise MediaValidationError(
            "Nieobsługiwany format pliku (rozpoznany na podstawie zawartości). "
            "System przyjmuje wyłącznie pliki MP4 (H.264/H.265 + AAC), MOV (H.264/H.265 + AAC) oraz MP3."
        )

    stream = _PrefixedInspectingStream(first_chunk, file_obj, inspector)
    sha256_hex, total_bytes = encrypt_stream_to_file(
        source=stream,
        dest_path=dest_path,
        dek=dek,
        base_nonce=base_nonce,
        task_id=task_id,
    )

    try:
        info: MediaInfo | None = None
        if candidate == "isobmff":
            assert isinstance(inspector, _StreamingIsobmffInspector)
            inspector.finalize()
            if not inspector.corrupt and inspector.moov_payload is not None:
                info = _parse_moov(inspector.ftyp_payload, inspector.moov_payload)
            else:
                # Try ffprobe over decrypted pipe if available
                info = _ffprobe_from_encrypted_pipe(dest_path, dek, base_nonce, task_id)
                if info is None:
                    raise MediaValidationError(
                        "Uszkodzony lub niekompletny plik wideo (brak poprawnej struktury kontenera MP4/MOV)."
                    )
        else:
            assert isinstance(inspector, _StreamingMp3Inspector)
            if inspector.valid_frames >= 1 and inspector.total_duration_s > 0:
                info = MediaInfo(
                    media_format="mp3",
                    video_codec=None,
                    audio_codec="mp3",
                    width=None,
                    height=None,
                    fps=None,
                    duration_s=round(inspector.total_duration_s, 3),
                )
            else:
                info = _ffprobe_from_encrypted_pipe(dest_path, dek, base_nonce, task_id)
                if info is None:
                    raise MediaValidationError(
                        "Uszkodzony lub nieprawidłowy plik MP3 (nie wykryto poprawnych ramek MPEG-1 Layer III)."
                    )

        info.sha256 = sha256_hex
        info.bytes_in = total_bytes
        return _validate_media_constraints(info)
    except Exception:
        secure_delete_file(dest_path)
        raise


def probe_audio_duration(path: Path) -> float:
    """Determine audio file duration in seconds (ffprobe -> wave -> pure-Python MP3 parser)."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                val = float(proc.stdout.strip())
                if val > 0:
                    return val
        except Exception:
            pass

    raw_head = path.read_bytes()[:16]
    if len(raw_head) >= 12 and raw_head[:4] == b"RIFF" and raw_head[8:12] == b"WAVE":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return frames / float(rate)
        except Exception as exc:
            raise MediaValidationError(f"Uszkodzony plik WAV próbki głosu: {exc}") from exc

    inspector = _StreamingMp3Inspector()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            inspector.feed(chunk)
    if inspector.valid_frames > 0 and inspector.total_duration_s > 0:
        return inspector.total_duration_s

    raise MediaValidationError(
        "Nieobsługiwany lub uszkodzony format próbki głosu. Prześlij poprawny plik WAV lub MP3."
    )


def validate_image_header(data: bytes) -> tuple[str, int, int] | None:
    """Validate image magic bytes (PNG/JPEG/BMP/WebP) and return (format, width, height) if parseable."""
    if len(data) < 24:
        return None
    # PNG
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return ("png", w, h)
    # JPEG
    if data[:3] == b"\xff\xd8\xff":
        pos = 2
        n = len(data)
        while pos + 4 < n:
            if data[pos] != 0xFF:
                pos += 1
                continue
            marker = data[pos + 1]
            pos += 2
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and pos + 7 <= n:
                h, w = struct.unpack(">HH", data[pos + 3 : pos + 7])
                return ("jpeg", w, h)
            pos += seg_len
        return ("jpeg", 0, 0)
    # BMP
    if data[:2] == b"BM" and len(data) >= 26:
        w, h = struct.unpack("<ii", data[18:26])
        return ("bmp", abs(w), abs(h))
    # WebP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("webp", 0, 0)
    return None
