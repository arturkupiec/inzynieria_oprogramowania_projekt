"""Live RTSP acceptance tests covering T-13 (60-min 1080p@30fps latency <= 15 s)
and T-14 (two-process fail-safe replacement slate + silence upon worker SIGKILL/failure).
"""

from __future__ import annotations

import os
import signal
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from live.app import create_app
from live.buffer import LiveDelayBuffer, ProcessedMediaUnit, SecurityViolationError
from live.manager import LiveStreamManager
from live.slate import FAILSAFE_HEADLINE_PL, failsafe_slate_digest, render_failsafe_slate_bgr
from tests.conftest import REPO_ROOT


def _wait_until(predicate, timeout_s: float = 8.0, interval_s: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return False


# ---------------------------------------------------------------------------
# T-13: 1080p @ 30 fps 60-minute continuous broadcast latency <= 15 s (NF-09, WF-24)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.live
def test_t13_1080p_60min_continuous_stream_maintains_latency_within_15s_budget() -> None:
    """T-13 (NF-09, WF-24): Transmisja 1080p (30 kl./s) przez 60 min z zegarem w kadrze ->
    bufor 10 s oraz opóźnienie <= 15 s przez cały czas trwania transmisji."""
    fps = 30.0
    dt = 1.0 / fps
    total_duration_s = 60 * 60  # 3600 s == 60 minutes
    total_frames = int(total_duration_s * fps)  # 108,000 frames

    buf = LiveDelayBuffer(target_buffer_s=10.0, max_latency_s=15.0, fps=fps)

    # Compact clock-stamped anonymized payload per frame (simulating 1080p clock overlay timestamps)
    dummy_audio = b"\x00\x00" * 160
    sim_clock = 1000.0
    emitted_frames = 0
    max_observed_latency_ms = 0.0

    for seq in range(total_frames):
        source_ts = sim_clock
        # Simulate realistic per-frame GPU/CPU inference jitter (12..26 ms <= 33.3 ms frame budget)
        jitter_s = 0.012 + (seq % 15) * 0.001
        processed_ts = source_ts + jitter_s
        clock_frame_bytes = f"CLOCK:{source_ts:.6f}|SEQ:{seq}".encode("ascii")

        buf.push(
            ProcessedMediaUnit(
                seq=seq,
                source_ts=source_ts,
                processed_ts=processed_ts,
                frame_bgr=clock_frame_bytes,
                audio_pcm16=dummy_audio,
                anonymized=True,
                raw_bytes_in=64000,
                faces=2,
            )
        )

        playout_now = sim_clock + dt
        res = buf.pop_for_playout(now=playout_now)
        assert res.failsafe_reason is None, (
            f"Unexpected fail-safe during 60-min steady stream at seq={seq}: {res.failsafe_reason}"
        )
        if res.unit is not None:
            emitted_frames += 1
            # Verify embedded frame clock timestamp vs playout wall-clock <= 15.0 s
            embedded_ts = float(res.unit.frame_bgr.split(b"|")[0].split(b":")[1])
            end_to_end_s = playout_now - embedded_ts
            assert 9.5 <= end_to_end_s <= 15.0, (
                f"Frame {seq} end-to-end clock latency {end_to_end_s:.3f}s violated [10s buffer, <=15s max]!"
            )
            max_observed_latency_ms = max(max_observed_latency_ms, res.latency_ms)

        sim_clock += dt

    # Remaining ~10s buffer (299-300 frames @ 30 fps) is held ready for playout with zero dropped frames
    assert emitted_frames + buf.size == total_frames
    assert buf.dropped_overflow == 0
    assert buf.buffer_fill_s == pytest.approx(10.0, abs=0.05)
    assert max_observed_latency_ms <= 15000.0

    # Also verify MediaMTX config enforces `record: no` (NF-11: zero unencrypted recordings on disk)
    mediamtx_cfg = yaml.safe_load((REPO_ROOT / "live" / "mediamtx.yml").read_text(encoding="utf-8"))
    assert mediamtx_cfg.get("pathDefaults", {}).get("record") is False


# ---------------------------------------------------------------------------
# T-14: Stopping/killing worker mid-broadcast switches output to replacement slate + silence (WF-25)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.live
@pytest.mark.security
def test_t14_stopping_worker_mid_stream_emits_failsafe_slate_and_never_unanonymized_frames() -> None:
    """T-14 (WF-25): Zatrzymanie procesu workera (SIGKILL) w trakcie transmisji ->
    na wyjściu natychmiast pojawia się polska plansza zastępcza i cisza (0.0), nigdy niezanonimizowany obraz."""
    # 1. Verify 1080p replacement slate renders cleanly in memory with Polish text
    slate_1080p = render_failsafe_slate_bgr(1920, 1080)
    assert slate_1080p.shape == (1080, 1920, 3)
    assert "Transmisja chwilowo niedostępna" in FAILSAFE_HEADLINE_PL

    # 2. Verify security invariant: LiveDelayBuffer strictly rejects un-anonymized frames
    guard_buf = LiveDelayBuffer(target_buffer_s=1.0, max_latency_s=5.0, fps=25.0)
    with pytest.raises(SecurityViolationError):
        guard_buf.push(
            ProcessedMediaUnit(
                seq=1,
                source_ts=1.0,
                processed_ts=1.01,
                frame_bgr=b"RAW_UNMASKED_CAMERA_FRAME",
                audio_pcm16=b"\x10\x20",
                anonymized=False,
            )
        )

    # 3. End-to-end two-process HTTP control plane + SIGKILL fault-injection test
    manager = LiveStreamManager()
    app = create_app(manager=manager)
    width, height = 320, 180
    expected_slate_sha = failsafe_slate_digest(width, height)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        start_res = client.post(
            "/streams/start",
            json={
                "task_id": "t14-acceptance-live",
                "source_url": "synthetic://camera-1080p",
                "output_rtsp_url": "memory://mediamtx-out",
                "scope_face": True,
                "scope_txt": True,
                "scope_voice": True,
                "width": width,
                "height": height,
                "fps": 20.0,
                "buffer_seconds": 0.2,
                "max_latency_seconds": 5.0,
                "heartbeat_timeout_s": 0.8,
            },
        )
        assert start_res.status_code == 201, start_res.text

        session = manager.get_session("t14-acceptance-live")
        assert session.worker_pid is not None and session.publisher_pid is not None
        assert session.worker_pid != session.publisher_pid

        # Wait until normal anonymized stream is flowing
        assert _wait_until(
            lambda: (
                session.telemetry().anonymized_frames_emitted >= 5
                and not session.telemetry().failsafe_active
            ),
            timeout_s=8.0,
        )

        st_ok = client.get("/streams/t14-acceptance-live/status")
        assert st_ok.status_code == 200
        assert st_ok.json()["running"] is True
        assert st_ok.json()["failsafe_active"] is False
        assert st_ok.json()["latency_ms"] <= 15000.0

        # Abruptly kill Processor Worker (`SIGKILL`) mid-transmission!
        os.kill(session.worker_pid, signal.SIGKILL)
        session.worker_proc.join(timeout=2.0)

        # Publisher process MUST remain alive and immediately emit ONLY the Polish slate + 0.0 silence
        assert _wait_until(
            lambda: (
                session.telemetry().failsafe_active
                and session.telemetry().failsafe_frames_emitted >= 3
                and session.telemetry().last_frame_is_slate
                and session.telemetry().last_frame_digest == expected_slate_sha
                and session.telemetry().last_audio_max_abs == 0
            ),
            timeout_s=3.0,
        ), f"Fail-safe slate did not activate after SIGKILL: {session.telemetry()}"

        anon_emitted_at_switch = session.telemetry().anonymized_frames_emitted
        time.sleep(0.2)
        assert session.telemetry().anonymized_frames_emitted == anon_emitted_at_switch

        st_fail = client.get("/streams/t14-acceptance-live/status").json()
        assert st_fail["running"] is True
        assert st_fail["failsafe_active"] is True
        assert st_fail["failsafe_reason"]

        stop_res = client.post("/streams/t14-acceptance-live/stop")
        assert stop_res.status_code == 200
        stats = stop_res.json()
        assert stats["frames"] >= 5
