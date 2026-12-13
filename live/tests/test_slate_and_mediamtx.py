"""Tests for fail-safe Polish slate, digital silence, and MediaMTX configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from live.slate import (
    FAILSAFE_HEADLINE_PL,
    failsafe_slate_digest,
    generate_silence_float32,
    generate_silence_pcm16,
    render_failsafe_slate_bgr,
    render_failsafe_slate_bytes,
)


def test_failsafe_slate_1080p_and_polish_message() -> None:
    assert "Transmisja chwilowo niedostępna" in FAILSAFE_HEADLINE_PL
    assert "trwa bezpieczne przetwarzanie" in FAILSAFE_HEADLINE_PL

    slate = render_failsafe_slate_bgr(1920, 1080)
    assert slate.shape == (1080, 1920, 3)
    assert slate.dtype == np.uint8
    # Must contain multiple distinct colors (background, stripes, card, text)
    assert np.unique(slate.reshape(-1, 3), axis=0).shape[0] >= 3

    raw = render_failsafe_slate_bytes(1920, 1080)
    assert len(raw) == 1920 * 1080 * 3
    assert len(failsafe_slate_digest(1920, 1080)) == 64


def test_silence_generators_are_exact_zero() -> None:
    f32 = generate_silence_float32(1600)
    assert f32.dtype == np.float32
    assert f32.shape == (1600,)
    assert float(np.max(np.abs(f32))) == 0.0

    pcm = generate_silence_pcm16(1600, channels=1)
    assert len(pcm) == 3200
    assert pcm == b"\x00" * 3200


def test_mediamtx_yaml_config_rtsp_8554_and_no_disk_recording() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "mediamtx.yml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    assert cfg["rtsp"] is True
    assert cfg["rtspAddress"] == ":8554"
    transports = set(cfg["rtspTransports"])
    assert {"tcp", "udp"}.issubset(transports)

    # NF-11: no unencrypted recording to disk anywhere in MediaMTX config
    assert cfg["pathDefaults"]["record"] is False
    for path_name, path_cfg in cfg["paths"].items():
        assert path_cfg.get("record", False) is False, f"record enabled on {path_name}"
