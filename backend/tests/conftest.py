"""Shared pytest fixtures and synthetic media generators for backend unit tests."""

from __future__ import annotations

import base64
import io
import os
import struct
import sys
import wave
import zlib
from pathlib import Path

import pyotp
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
for p in (str(BACKEND_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.db import Base, configure_database, get_session_factory
from app.main import create_app
from app.seed import seed_database
from shared.config import get_settings

TEST_MASTER_KEY_B64 = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
TEST_RESTORER_PASSWORD = "Restorer!MasterKey2026"

ADMIN_CREDS = ("admin", "Admin!ChangeMe2026", "JBSWY3DPEHPK3PXP")
EDITOR_CREDS = ("redaktor", "Redaktor!ChangeMe2026", "KRSXG5CTMVRXEZLU")
RESTORER_CREDS = ("uprawniony", "Uprawniony!ChangeMe2026", "MFRGGZDFMZTWQ2LK")


@pytest.fixture()
def env_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_rw.db"
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("STORAGE_ROOT", str(storage_dir))
    monkeypatch.setenv("SERVER_MASTER_KEY", TEST_MASTER_KEY_B64)
    monkeypatch.setenv("RESTORER_KEY_PASSWORD", TEST_RESTORER_PASSWORD)
    monkeypatch.setenv("COOKIE_SECURE", "false")
    monkeypatch.setenv("SESSION_IDLE_TIMEOUT_S", "1800")
    monkeypatch.setenv("MAX_LOGIN_ATTEMPTS", "5")
    monkeypatch.setenv("LOCKOUT_DURATION_S", "900")
    monkeypatch.setenv("CELERY_DISPATCH_ENABLED", "false")
    monkeypatch.setenv("REPORTER_EXTRACTION_MODE", "local")
    monkeypatch.setenv("BOOTSTRAP_ADMIN_LOGIN", ADMIN_CREDS[0])
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", ADMIN_CREDS[1])
    monkeypatch.setenv("BOOTSTRAP_ADMIN_TOTP_SECRET", ADMIN_CREDS[2])
    monkeypatch.setenv("BOOTSTRAP_EDITOR_LOGIN", EDITOR_CREDS[0])
    monkeypatch.setenv("BOOTSTRAP_EDITOR_PASSWORD", EDITOR_CREDS[1])
    monkeypatch.setenv("BOOTSTRAP_EDITOR_TOTP_SECRET", EDITOR_CREDS[2])
    monkeypatch.setenv("BOOTSTRAP_RESTORER_LOGIN", RESTORER_CREDS[0])
    monkeypatch.setenv("BOOTSTRAP_RESTORER_PASSWORD", RESTORER_CREDS[1])
    monkeypatch.setenv("BOOTSTRAP_RESTORER_TOTP_SECRET", RESTORER_CREDS[2])

    get_settings.cache_clear()
    engine = configure_database(f"sqlite:///{db_file}")
    Base.metadata.create_all(bind=engine)

    with get_session_factory()() as db:
        seed_database(db)

    yield {"db_file": db_file, "storage_dir": storage_dir, "engine": engine}

    engine.dispose()
    get_settings.cache_clear()


@pytest.fixture()
def client(env_setup):
    app = create_app()
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def db_session(env_setup):
    with get_session_factory()() as db:
        yield db


def totp_now(secret: str) -> str:
    return pyotp.TOTP(secret).now()


def login_as(client: TestClient, creds: tuple[str, str, str]) -> dict:
    login, password, secret = creds
    resp = client.post(
        "/api/auth/login",
        json={"login": login, "password": password, "totp_code": totp_now(secret)},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _box(btype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def make_valid_mp4(
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    duration_s: float = 10.0,
    video_fourcc: bytes = b"avc1",
    audio_fourcc: bytes | None = b"mp4a",
    major_brand: bytes = b"isom",
) -> bytes:
    """Build a minimal structurally valid MP4/MOV byte stream parseable by ISO BMFF parsers."""
    ftyp = _box(b"ftyp", major_brand + struct.pack(">I", 512) + major_brand + b"iso2")

    timescale = 1000
    dur_units = int(round(duration_s * timescale))
    # mvhd version 0: 4(ver+flags) + 4(c) + 4(m) + 4(ts) + 4(dur) + 80(rest) = 100
    mvhd = _box(b"mvhd", struct.pack(">IIIIII", 0, 0, 0, timescale, dur_units, 0x00010000) + b"\x00" * 76)

    # Video track
    tkhd_v = _box(
        b"tkhd",
        b"\x00" * 76 + struct.pack(">II", width << 16, height << 16),
    )
    v_ts = 90000
    v_dur = int(round(duration_s * v_ts))
    mdhd_v = _box(b"mdhd", struct.pack(">IIIII", 0, 0, 0, v_ts, v_dur) + b"\x00" * 4)
    hdlr_v = _box(b"hdlr", b"\x00" * 8 + b"vide" + b"\x00" * 16)
    # Visual sample entry: size(4) + fourcc(4) + 6 res + 2 idx + 16 res + width(2) + height(2) + 50 res
    v_entry_body = b"\x00" * 6 + struct.pack(">H", 1) + b"\x00" * 16 + struct.pack(">HH", width, height) + b"\x00" * 50
    v_entry = struct.pack(">I4s", 8 + len(v_entry_body), video_fourcc) + v_entry_body
    stsd_v = _box(b"stsd", struct.pack(">II", 0, 1) + v_entry)
    sample_count = max(1, int(round(duration_s * fps)))
    sample_delta = max(1, int(round(v_ts / fps)))
    stts_v = _box(b"stts", struct.pack(">IIII", 0, 1, sample_count, sample_delta))
    stbl_v = _box(b"stbl", stsd_v + stts_v)
    minf_v = _box(b"minf", stbl_v)
    mdia_v = _box(b"mdia", mdhd_v + hdlr_v + minf_v)
    trak_v = _box(b"trak", tkhd_v + mdia_v)

    traks = trak_v
    if audio_fourcc is not None:
        tkhd_a = _box(b"tkhd", b"\x00" * 84)
        mdhd_a = _box(b"mdhd", struct.pack(">IIIII", 0, 0, 0, 48000, int(round(duration_s * 48000))) + b"\x00" * 4)
        hdlr_a = _box(b"hdlr", b"\x00" * 8 + b"soun" + b"\x00" * 16)
        a_entry_body = b"\x00" * 28
        a_entry = struct.pack(">I4s", 8 + len(a_entry_body), audio_fourcc) + a_entry_body
        stsd_a = _box(b"stsd", struct.pack(">II", 0, 1) + a_entry)
        stbl_a = _box(b"stbl", stsd_a)
        minf_a = _box(b"minf", stbl_a)
        mdia_a = _box(b"mdia", mdhd_a + hdlr_a + minf_a)
        traks += _box(b"trak", tkhd_a + mdia_a)

    moov = _box(b"moov", mvhd + traks)
    mdat = _box(b"mdat", b"\x00\x01\x02\x03" * 256)
    return ftyp + moov + mdat


def make_valid_mp3(duration_s: float = 10.0) -> bytes:
    """Build valid ID3v2 + MPEG-1 Layer III (128 kbps, 44.1 kHz) frames of given duration."""
    # Header: 0xFF 0xFB 0x90 0x00 -> MPEG-1, Layer III, no CRC, 128 kbps, 44100 Hz, padding=0
    # Frame length = (144000 * 128) // 44100 = 417 bytes; each frame = 1152 / 44100 s (~0.026122 s)
    header = bytes([0xFF, 0xFB, 0x90, 0x00])
    frame_len = (144000 * 128) // 44100
    frame = header + b"\x55" * (frame_len - 4)
    n_frames = max(1, int(round(duration_s * 44100 / 1152)))
    id3 = b"ID3\x03\x00\x00\x00\x00\x00\x00"
    return id3 + frame * n_frames


def make_valid_wav(duration_s: float = 35.0, sample_rate: int = 8000) -> bytes:
    """Build a valid mono 16-bit PCM WAV file of specified duration."""
    buf = io.BytesIO()
    n_frames = int(round(duration_s * sample_rate))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x10\x00" * n_frames)
    return buf.getvalue()


def make_png(width: int = 64, height: int = 64, uniform: bool = False, marker: bytes = b"") -> bytes:
    """Build a valid RGB PNG image (either varied pixel content or uniform blank)."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    rows = []
    for y in range(height):
        if uniform:
            row = b"\x00" + bytes([128, 128, 128]) * width
        else:
            row = b"\x00" + bytes(((x * 7 + y * 13) % 256, (x * 3 + y * 11) % 256, (x + y * 5) % 256)[i % 3] for x in range(width) for i in range(3))
        rows.append(row)
    idat = _chunk(b"IDAT", zlib.compress(b"".join(rows)))
    extra = _chunk(b"tEXt", marker) if marker else b""
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + extra + idat + iend
