"""Acceptance tests for two-process Fail-Safe mechanism (WF-25, T-14).

Verifies that:
1. Killing `Processor Worker` with `SIGKILL` immediately switches `Publisher`
   output to the Polish fail-safe slate and exact audio silence (0.0).
2. Un-anonymized media NEVER reaches the output under any fault mode.
3. Worker crash, heartbeat stall, and latency budget overflow all trigger fail-safe.
"""

from __future__ import annotations

import os
import signal
import time

from live.manager import LiveStreamManager
from live.schemas import StartStreamRequest
from live.slate import failsafe_slate_digest


def _wait_until(predicate, timeout_s: float = 6.0, interval_s: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return False


def test_t14_sigkill_worker_switches_immediately_to_failsafe_slate_and_silence() -> None:
    """T-14: Kill Processor Worker with SIGKILL -> immediate Polish slate + 0.0 silence."""
    manager = LiveStreamManager()
    w, h = 320, 180
    expected_slate_digest = failsafe_slate_digest(w, h)

    try:
        req = StartStreamRequest(
            task_id="t14-sigkill",
            source_url="synthetic://camera-t14",
            output_rtsp_url="memory://out-t14",
            scope_face=True,
            scope_txt=True,
            scope_voice=True,
            width=w,
            height=h,
            fps=20.0,
            buffer_seconds=0.2,
            max_latency_seconds=5.0,
            heartbeat_timeout_s=1.0,
        )
        manager.start_stream(req)
        session = manager.get_session("t14-sigkill")

        # Verify genuine two-process isolation
        assert session.worker_pid is not None
        assert session.publisher_pid is not None
        assert session.worker_pid != session.publisher_pid

        # Wait until normal anonymized stream is flowing
        assert _wait_until(
            lambda: (
                session.telemetry().anonymized_frames_emitted >= 5
                and not session.telemetry().failsafe_active
                and not session.telemetry().last_frame_is_slate
                and session.telemetry().last_audio_max_abs > 0
            ),
            timeout_s=8.0,
        ), f"Normal anonymized playout did not start: {session.telemetry()}"

        status_before = manager.get_status("t14-sigkill")
        assert status_before.running is True
        assert status_before.failsafe_active is False
        assert status_before.latency_ms <= 5000.0

        # T-14 fault injection: SIGKILL the Processor Worker abruptly!
        os.kill(session.worker_pid, signal.SIGKILL)
        session.worker_proc.join(timeout=2.0)
        assert not session.worker_proc.is_alive()

        # Publisher MUST stay alive and switch IMMEDIATELY to fail-safe slate + silence
        assert _wait_until(
            lambda: (
                session.telemetry().failsafe_active
                and session.telemetry().failsafe_frames_emitted >= 3
                and session.telemetry().last_frame_is_slate
                and session.telemetry().last_frame_digest == expected_slate_digest
                and session.telemetry().last_audio_max_abs == 0
            ),
            timeout_s=2.0,
        ), f"Fail-safe did not activate immediately after SIGKILL: {session.telemetry()}"

        assert session.publisher_proc.is_alive()
        anon_count_at_failsafe = session.telemetry().anonymized_frames_emitted
        time.sleep(0.25)
        after_t = session.telemetry()

        # Zero further non-slate frames may ever be emitted after worker death
        assert after_t.anonymized_frames_emitted == anon_count_at_failsafe
        assert after_t.failsafe_active is True
        assert after_t.failsafe_reason is not None and len(after_t.failsafe_reason) > 0
        assert after_t.last_frame_digest == expected_slate_digest
        assert after_t.last_audio_max_abs == 0

        status_after = manager.get_status("t14-sigkill")
        assert status_after.running is True
        assert status_after.failsafe_active is True
        assert status_after.failsafe_reason is not None
    finally:
        stats = manager.stop_stream("t14-sigkill")
        assert stats.frames > 0
        manager.shutdown_all()


def test_worker_exception_triggers_failsafe() -> None:
    """Unhandled exception inside Processor Worker immediately triggers fail-safe."""
    manager = LiveStreamManager()
    w, h = 320, 180
    expected_slate_digest = failsafe_slate_digest(w, h)

    try:
        req = StartStreamRequest(
            task_id="t14-crash",
            source_url="synthetic://camera?crash_after=8",
            output_rtsp_url="memory://out-crash",
            scope_face=True,
            scope_txt=False,
            scope_voice=True,
            width=w,
            height=h,
            fps=20.0,
            buffer_seconds=0.1,
            max_latency_seconds=5.0,
            heartbeat_timeout_s=1.0,
        )
        manager.start_stream(req)
        session = manager.get_session("t14-crash")

        assert _wait_until(
            lambda: (
                session.telemetry().failsafe_active
                and session.telemetry().failsafe_frames_emitted >= 2
                and session.telemetry().last_frame_digest == expected_slate_digest
                and session.telemetry().last_audio_max_abs == 0
            ),
            timeout_s=6.0,
        ), f"Worker exception did not trigger fail-safe: {session.telemetry()}"

        status = manager.get_status("t14-crash")
        assert status.failsafe_active is True
        assert status.failsafe_reason is not None
    finally:
        manager.shutdown_all()


def test_worker_heartbeat_stall_triggers_failsafe() -> None:
    """Hung/stalled Processor Worker triggers fail-safe via heartbeat timeout."""
    manager = LiveStreamManager()
    w, h = 320, 180
    expected_slate_digest = failsafe_slate_digest(w, h)

    try:
        req = StartStreamRequest(
            task_id="t14-stall",
            source_url="synthetic://camera?stall_after=6",
            output_rtsp_url="memory://out-stall",
            scope_face=True,
            scope_txt=False,
            scope_voice=False,
            width=w,
            height=h,
            fps=20.0,
            buffer_seconds=0.1,
            max_latency_seconds=5.0,
            heartbeat_timeout_s=0.4,
        )
        manager.start_stream(req)
        session = manager.get_session("t14-stall")

        assert _wait_until(
            lambda: (
                session.telemetry().failsafe_active
                and session.telemetry().failsafe_frames_emitted >= 2
                and session.telemetry().last_frame_digest == expected_slate_digest
                and session.telemetry().last_audio_max_abs == 0
            ),
            timeout_s=6.0,
        ), f"Worker stall did not trigger fail-safe: {session.telemetry()}"
    finally:
        manager.shutdown_all()


def test_worker_latency_budget_overflow_triggers_failsafe() -> None:
    """Slow processing that exceeds max_latency_seconds triggers immediate fail-safe."""
    manager = LiveStreamManager()
    w, h = 320, 180
    expected_slate_digest = failsafe_slate_digest(w, h)

    try:
        req = StartStreamRequest(
            task_id="t14-latency",
            source_url="synthetic://camera?slow_ms=250&realtime=0",
            output_rtsp_url="memory://out-latency",
            scope_face=True,
            scope_txt=False,
            scope_voice=False,
            width=w,
            height=h,
            fps=20.0,
            buffer_seconds=0.1,
            max_latency_seconds=0.2,
            heartbeat_timeout_s=2.0,
        )
        manager.start_stream(req)
        session = manager.get_session("t14-latency")

        assert _wait_until(
            lambda: (
                session.telemetry().failsafe_active
                and session.telemetry().failsafe_frames_emitted >= 2
                and session.telemetry().last_frame_digest == expected_slate_digest
                and session.telemetry().last_audio_max_abs == 0
            ),
            timeout_s=6.0,
        ), f"Latency overflow did not trigger fail-safe: {session.telemetry()}"
    finally:
        manager.shutdown_all()
