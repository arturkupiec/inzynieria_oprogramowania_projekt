"""Tests for LiveDelayBuffer (10 s buffer, <= 15 s NF-09 latency, T-13, security invariant)."""

from __future__ import annotations

import pytest

from live.buffer import LiveDelayBuffer, ProcessedMediaUnit, SecurityViolationError


def _make_unit(seq: int, source_ts: float, anonymized: bool = True) -> ProcessedMediaUnit:
    return ProcessedMediaUnit(
        seq=seq,
        source_ts=source_ts,
        processed_ts=source_ts + 0.05,
        frame_bgr=b"\x10" * 12,
        audio_pcm16=b"\x01\x00" * 4,
        anonymized=anonymized,
        raw_bytes_in=20,
    )


def test_buffer_rejects_unanonymized_frame() -> None:
    buf = LiveDelayBuffer(target_buffer_s=10.0, max_latency_s=15.0, fps=30.0)
    with pytest.raises(SecurityViolationError):
        buf.push(_make_unit(seq=0, source_ts=100.0, anonymized=False))
    assert buf.size == 0


def test_buffer_10s_priming_and_steady_latency_t13_60min_simulation() -> None:
    """T-13 / NF-09: 60-minute continuous 30 fps simulation maintains latency <= 15 s."""
    fps = 30.0
    dt = 1.0 / fps
    buf = LiveDelayBuffer(target_buffer_s=10.0, max_latency_s=15.0, fps=fps)

    t0 = 1000.0
    max_observed_latency_ms = 0.0
    emitted = 0

    # Simulate 60 minutes (3600 s * 30 fps = 108,000 frames) in virtual monotonic time
    total_frames = 3600 * int(fps)
    for idx in range(total_frames):
        now = t0 + idx * dt
        # Source frame arrives with 0.35 s processing delay
        buf.push(_make_unit(seq=idx, source_ts=now - 0.35, anonymized=True))
        res = buf.pop_for_playout(now=now)
        assert res.failsafe_reason is None
        if idx < 290:
            # During first ~9.65 s buffer is warming up
            if res.warming_up:
                continue
        if res.unit is not None:
            emitted += 1
            max_observed_latency_ms = max(max_observed_latency_ms, res.latency_ms)
            assert res.latency_ms <= 15_000.0
        assert buf.size <= buf.max_frames

    assert emitted > total_frames - 320
    assert 9_500.0 <= max_observed_latency_ms <= 11_000.0
    assert buf.buffer_fill_s == pytest.approx(9.67, abs=0.5)


def test_buffer_triggers_failsafe_when_latency_exceeds_15s() -> None:
    buf = LiveDelayBuffer(target_buffer_s=10.0, max_latency_s=15.0, fps=30.0)
    buf.push(_make_unit(seq=0, source_ts=100.0, anonymized=True))

    res = buf.pop_for_playout(now=115.5)
    assert res.unit is None
    assert res.failsafe_reason is not None
    assert "opóźnienie" in res.failsafe_reason.lower()
    assert buf.size == 0  # Stale frames flushed immediately


def test_buffer_triggers_failsafe_on_underrun_after_priming() -> None:
    buf = LiveDelayBuffer(target_buffer_s=0.1, max_latency_s=15.0, fps=10.0)
    buf.push(_make_unit(seq=0, source_ts=100.0, anonymized=True))
    first = buf.pop_for_playout(now=100.2)
    assert first.unit is not None
    assert buf.primed is True

    # Buffer is now empty while primed -> underrun triggers fail-safe
    second = buf.pop_for_playout(now=100.3)
    assert second.unit is None
    assert second.failsafe_reason is not None
    assert "bufor" in second.failsafe_reason.lower()


def test_fps_telemetry_measurement() -> None:
    buf = LiveDelayBuffer(target_buffer_s=1.0, max_latency_s=15.0, fps=30.0)
    for i in range(31):
        buf.record_output_frame(now=500.0 + i / 30.0)
    measured = buf.current_fps(now=501.0)
    assert measured == pytest.approx(30.0, abs=0.5)
