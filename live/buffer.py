"""In-memory delay buffer and latency/FPS telemetry for live RTSP streaming.

Enforces:
- 10 s target buffering (`LIVE_BUFFER_SECONDS=10`, WF-24 / Section 7.3)
- <= 15 s maximum end-to-end latency (`LIVE_MAX_LATENCY_SECONDS=15`, NF-09)
- Strict security invariant: ONLY frames explicitly marked `anonymized=True`
  may enter or leave the buffer (WF-25).
- Zero unencrypted disk writes (pure RAM ring/deque, NF-11).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field


class SecurityViolationError(RuntimeError):
    """Raised if un-anonymized media is ever passed to the live output buffer."""


@dataclass(slots=True)
class ProcessedMediaUnit:
    """One anonymized video frame paired with its corresponding anonymized audio slice."""

    seq: int
    source_ts: float
    processed_ts: float
    frame_bgr: bytes
    audio_pcm16: bytes
    anonymized: bool = True
    raw_bytes_in: int = 0
    faces: int = 0
    plates: int = 0
    texts: int = 0
    words_removed: int = 0
    processing_s: float = 0.0


@dataclass(slots=True)
class BufferPopResult:
    unit: ProcessedMediaUnit | None = None
    failsafe_reason: str | None = None
    warming_up: bool = False
    latency_ms: float = 0.0


@dataclass
class LiveDelayBuffer:
    """Thread-safe in-memory delay buffer with strict latency and security bounds."""

    target_buffer_s: float = 10.0
    max_latency_s: float = 15.0
    fps: float = 30.0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _queue: deque[ProcessedMediaUnit] = field(default_factory=deque, init=False, repr=False)
    _emit_timestamps: deque[float] = field(default_factory=deque, init=False, repr=False)
    _primed: bool = field(default=False, init=False)
    _last_latency_ms: float = field(default=0.0, init=False)
    _dropped_overflow: int = field(default=0, init=False)
    _max_frames: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError("FPS musi być liczbą dodatnią.")
        if self.target_buffer_s < 0:
            raise ValueError("Czas buforowania nie może być ujemny.")
        if self.max_latency_s <= 0:
            raise ValueError("Maksymalne opóźnienie musi być dodatnie.")
        if self.target_buffer_s > self.max_latency_s:
            raise ValueError(
                "Czas buforowania nie może przekraczać maksymalnego opóźnienia."
            )
        # Hard memory cap proportional to max_latency_s (prevents unbounded RAM growth)
        self._max_frames = max(4, int(math.ceil((self.max_latency_s + 2.0) * self.fps)))

    @property
    def max_frames(self) -> int:
        return self._max_frames

    @property
    def primed(self) -> bool:
        with self._lock:
            return self._primed

    @property
    def dropped_overflow(self) -> int:
        with self._lock:
            return self._dropped_overflow

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def buffer_fill_s(self) -> float:
        with self._lock:
            return round(len(self._queue) / self.fps, 3)

    @property
    def last_latency_ms(self) -> float:
        with self._lock:
            return round(self._last_latency_ms, 2)

    def push(self, unit: ProcessedMediaUnit) -> None:
        """Enqueue a verified anonymized media unit."""
        if not unit.anonymized:
            raise SecurityViolationError(
                "Próba umieszczenia niezanonimizowanego materiału w buforze wyjściowym RTSP."
            )
        with self._lock:
            while len(self._queue) >= self._max_frames:
                self._queue.popleft()
                self._dropped_overflow += 1
            self._queue.append(unit)

    def pop_for_playout(self, now: float | None = None) -> BufferPopResult:
        """Pop the next anonymized unit ready for playout, enforcing latency budget."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if not self._queue:
                if not self._primed:
                    return BufferPopResult(unit=None, warming_up=True, latency_ms=0.0)
                return BufferPopResult(
                    unit=None,
                    failsafe_reason=(
                        "Bufor transmisji jest pusty — przetwarzanie nie nadąża za strumieniem."
                    ),
                    latency_ms=self._last_latency_ms,
                )

            oldest = self._queue[0]
            age_s = max(0.0, ts - oldest.source_ts)
            age_ms = age_s * 1000.0

            # Hard NF-09 / WF-25 latency budget check
            if age_s > self.max_latency_s:
                self._queue.clear()
                self._primed = False
                self._last_latency_ms = age_ms
                return BufferPopResult(
                    unit=None,
                    failsafe_reason=(
                        f"Przekroczono maksymalne opóźnienie transmisji "
                        f"({age_s:.2f} s > {self.max_latency_s:.1f} s)."
                    ),
                    latency_ms=age_ms,
                )

            # Warm-up until the target buffer delay has accumulated
            if not self._primed:
                fill_s = len(self._queue) / self.fps
                if self.target_buffer_s == 0.0 or fill_s >= self.target_buffer_s or age_s >= self.target_buffer_s:
                    self._primed = True
                else:
                    return BufferPopResult(
                        unit=None,
                        warming_up=True,
                        latency_ms=age_ms,
                    )

            unit = self._queue.popleft()
            if not unit.anonymized:
                raise SecurityViolationError(
                    "Wykryto niezanonimizowaną klatkę przy odczycie z bufora."
                )
            self._last_latency_ms = age_ms
            return BufferPopResult(unit=unit, warming_up=False, latency_ms=age_ms)

    def record_output_frame(self, now: float | None = None) -> None:
        """Record an emitted output frame timestamp for FPS telemetry."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._emit_timestamps.append(ts)
            cutoff = ts - 2.0
            while len(self._emit_timestamps) > 2 and self._emit_timestamps[0] < cutoff:
                self._emit_timestamps.popleft()

    def current_fps(self, now: float | None = None) -> float:
        """Compute measured output FPS over the recent sliding window."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            cutoff = ts - 2.0
            while len(self._emit_timestamps) > 2 and self._emit_timestamps[0] < cutoff:
                self._emit_timestamps.popleft()
            count = len(self._emit_timestamps)
            if count < 2:
                return 0.0
            span = self._emit_timestamps[-1] - self._emit_timestamps[0]
            if span <= 0.0:
                return 0.0
            return round((count - 1) / span, 2)

    def clear(self) -> None:
        """Immediately flush all buffered frames (e.g., on fail-safe activation or stop)."""
        with self._lock:
            self._queue.clear()
            self._primed = False
