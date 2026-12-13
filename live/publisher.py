"""Isolated Publisher OS process with strict Fail-Safe state machine.

Security guarantee (WF-25, T-14):
- `PublisherConfig` DOES NOT even contain `source_url`. The Publisher physically
  cannot read raw un-anonymized input media.
- It only publishes frames arriving via IPC from `Processor Worker` with
  `anonymized=True`, buffered in RAM (`LiveDelayBuffer`).
- Upon ANY fault condition:
  1. `Processor Worker` death (`SIGKILL` / unexpected exit detected instantly via OS pipe EOF),
  2. `Processor Worker` fault/EOF message,
  3. Heartbeat timeout (`now - last_heartbeat > heartbeat_timeout_s`),
  4. Delay buffer underrun after priming, or
  5. End-to-end latency exceeding `max_latency_seconds` (15 s, NF-09),
  Publisher IMMEDIATELY flushes the buffer, activates `failsafe_active=True` with a
  Polish `failsafe_reason`, and publishes the 1080p Polish fail-safe slate + exact
  audio silence (`0.0`).
"""

from __future__ import annotations

import hashlib
import queue
import signal
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue as MPQueue
from multiprocessing.synchronize import Event as MPEvent

import numpy as np

from live.buffer import LiveDelayBuffer, ProcessedMediaUnit, SecurityViolationError
from live.ffmpeg_io import (
    DEFAULT_AUDIO_CHANNELS,
    DEFAULT_AUDIO_SAMPLE_RATE,
    create_media_sink,
    samples_for_frame,
)
from live.slate import (
    failsafe_slate_digest,
    generate_silence_pcm16,
    render_failsafe_slate_bytes,
)


@dataclass(frozen=True)
class PublisherConfig:
    """Publisher configuration — intentionally excludes `source_url`."""

    task_id: str
    output_rtsp_url: str
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE
    channels: int = DEFAULT_AUDIO_CHANNELS
    buffer_seconds: float = 10.0
    max_latency_seconds: float = 15.0
    heartbeat_timeout_s: float = 1.5


@dataclass
class PublisherTelemetry:
    """Telemetry snapshot pushed from Publisher process to FastAPI control plane."""

    task_id: str
    running: bool = True
    failsafe_active: bool = False
    failsafe_reason: str | None = None
    latency_ms: float = 0.0
    fps: float = 0.0
    buffer_fill_s: float = 0.0
    faces: int = 0
    plates: int = 0
    texts: int = 0
    words_removed: int = 0
    frames: int = 0
    anonymized_frames_emitted: int = 0
    failsafe_frames_emitted: int = 0
    bytes_in: int = 0
    processing_s: float = 0.0
    duration_s: int = 0
    rtf: float = 0.0
    last_frame_digest: str | None = None
    last_frame_is_slate: bool = False
    last_audio_max_abs: int = 0


def _check_worker_pipe_alive(liveness_read_conn: Connection) -> bool:
    """Instant OS-level check for worker death (detects SIGKILL immediately via EOF)."""
    try:
        if liveness_read_conn.poll(0.0):
            # Pipe is readable only when closed (EOF) or unexpected data written
            try:
                liveness_read_conn.recv()
            except EOFError:
                return False
    except (EOFError, OSError):
        return False
    return True


def _audio_max_abs(audio_pcm16: bytes) -> int:
    if not audio_pcm16:
        return 0
    arr = np.frombuffer(audio_pcm16, dtype=np.int16)
    return int(np.max(np.abs(arr))) if arr.size else 0


def publisher_process_main(
    config: PublisherConfig,
    data_queue: MPQueue,
    stop_event: MPEvent,
    liveness_read_conn: Connection,
    status_write_conn: Connection,
) -> None:
    """Entry point for the isolated Publisher OS process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Pre-render fail-safe slate strictly in RAM (zero disk writes)
    slate_bytes = render_failsafe_slate_bytes(config.width, config.height)
    slate_digest = failsafe_slate_digest(config.width, config.height)
    expected_frame_bytes = config.width * config.height * 3

    delay_buffer = LiveDelayBuffer(
        target_buffer_s=config.buffer_seconds,
        max_latency_s=config.max_latency_seconds,
        fps=config.fps,
    )

    sink = create_media_sink(
        output_rtsp_url=config.output_rtsp_url,
        width=config.width,
        height=config.height,
        fps=config.fps,
        sample_rate=config.sample_rate,
        channels=config.channels,
    )

    start_ts = time.monotonic()
    last_heartbeat_ts = start_ts
    worker_ready = False
    failsafe_active = False
    failsafe_reason: str | None = None
    worker_dead = False

    # Running TaskStats accumulators
    max_faces = 0
    max_plates = 0
    max_texts = 0
    total_words_removed = 0
    total_frames_emitted = 0
    anonymized_frames_emitted = 0
    failsafe_frames_emitted = 0
    total_bytes_in = 0
    total_processing_s = 0.0
    last_frame_digest: str | None = None
    last_frame_is_slate = False
    last_audio_max = 0

    frame_interval = 1.0 / config.fps
    next_tick = start_ts
    last_status_push = 0.0

    def trigger_failsafe(reason: str) -> None:
        nonlocal failsafe_active, failsafe_reason
        if not failsafe_active:
            failsafe_active = True
            failsafe_reason = reason
            # Flush buffered frames so fail-safe slate appears IMMEDIATELY (WF-25, T-14)
            delay_buffer.clear()

    def push_telemetry(running: bool, now: float) -> None:
        nonlocal last_status_push
        elapsed = max(0.001, now - start_ts)
        rtf = round(total_processing_s / elapsed, 3) if total_processing_s > 0 else 0.0
        snap = PublisherTelemetry(
            task_id=config.task_id,
            running=running,
            failsafe_active=failsafe_active,
            failsafe_reason=failsafe_reason,
            latency_ms=delay_buffer.last_latency_ms,
            fps=delay_buffer.current_fps(now),
            buffer_fill_s=delay_buffer.buffer_fill_s,
            faces=max_faces,
            plates=max_plates,
            texts=max_texts,
            words_removed=total_words_removed,
            frames=total_frames_emitted,
            anonymized_frames_emitted=anonymized_frames_emitted,
            failsafe_frames_emitted=failsafe_frames_emitted,
            bytes_in=total_bytes_in,
            processing_s=round(total_processing_s, 3),
            duration_s=int(round(elapsed)),
            rtf=rtf,
            last_frame_digest=last_frame_digest,
            last_frame_is_slate=last_frame_is_slate,
            last_audio_max_abs=last_audio_max,
        )
        try:
            status_write_conn.send(snap)
            last_status_push = now
        except (BrokenPipeError, OSError):
            pass

    try:
        while not stop_event.is_set():
            now = time.monotonic()

            # 1. Drain all currently available IPC packets without blocking
            drained = 0
            while drained < 64:
                try:
                    msg = data_queue.get_nowait()
                except queue.Empty:
                    break
                except (EOFError, OSError, ValueError):
                    worker_dead = True
                    trigger_failsafe(
                        "Utracono kanał komunikacji z procesem przetwarzania."
                    )
                    break

                drained += 1
                kind = msg[0]
                payload = msg[1]
                if kind == "ready":
                    worker_ready = True
                    last_heartbeat_ts = now
                elif kind == "heartbeat":
                    last_heartbeat_ts = now
                elif kind == "fault":
                    trigger_failsafe(str(payload))
                elif kind == "eof":
                    trigger_failsafe(str(payload))
                elif kind == "media":
                    last_heartbeat_ts = now
                    unit: ProcessedMediaUnit = payload
                    # Once worker has died/faulted, do not accept further units
                    if failsafe_active and worker_dead:
                        continue
                    try:
                        if len(unit.frame_bgr) != expected_frame_bytes:
                            raise SecurityViolationError(
                                "Niezgodny rozmiar przetworzonej klatki wideo."
                            )
                        delay_buffer.push(unit)
                        max_faces = max(max_faces, unit.faces)
                        max_plates = max(max_plates, unit.plates)
                        max_texts = max(max_texts, unit.texts)
                        total_words_removed += unit.words_removed
                        total_bytes_in += unit.raw_bytes_in
                        total_processing_s += unit.processing_s
                    except SecurityViolationError as sec_exc:
                        trigger_failsafe(f"Naruszenie reguły bezpieczeństwa: {sec_exc}")

            # 2. Instant OS-level check for Processor Worker death (SIGKILL / crash)
            if not worker_dead and not _check_worker_pipe_alive(liveness_read_conn):
                worker_dead = True
                trigger_failsafe(
                    "Proces przetwarzania został nieoczekiwanie zatrzymany (awaria workera)."
                )

            # 3. Heartbeat timeout check (covers worker hang / deadlock / SIGSTOP)
            hb_grace = config.heartbeat_timeout_s if worker_ready else max(3.0, config.heartbeat_timeout_s)
            if not failsafe_active and (now - last_heartbeat_ts) > hb_grace:
                trigger_failsafe(
                    f"Przekroczono limit czasu odpowiedzi procesu przetwarzania "
                    f"({now - last_heartbeat_ts:.1f} s)."
                )

            # 4. Playout pacing at target FPS
            if now < next_tick:
                sleep_s = min(0.015, next_tick - now)
                if sleep_s > 0:
                    time.sleep(sleep_s)
                continue

            next_tick = max(now + frame_interval * 0.5, next_tick + frame_interval)
            n_samples = samples_for_frame(
                total_frames_emitted, config.sample_rate, config.fps
            )
            silence_bytes = generate_silence_pcm16(n_samples, config.channels)

            prev_failsafe = failsafe_active
            emit_frame: bytes
            emit_audio: bytes
            is_slate: bool

            if failsafe_active:
                emit_frame = slate_bytes
                emit_audio = silence_bytes
                is_slate = True
            else:
                popped = delay_buffer.pop_for_playout(now)
                if popped.failsafe_reason is not None:
                    trigger_failsafe(popped.failsafe_reason)
                    emit_frame = slate_bytes
                    emit_audio = silence_bytes
                    is_slate = True
                elif popped.unit is not None:
                    emit_frame = popped.unit.frame_bgr
                    emit_audio = popped.unit.audio_pcm16
                    is_slate = False
                else:
                    # Initial buffer warm-up: safely emit slate + silence (NEVER raw media!)
                    emit_frame = slate_bytes
                    emit_audio = silence_bytes
                    is_slate = True

            sink.write(emit_frame, emit_audio, is_failsafe=is_slate)
            delay_buffer.record_output_frame(now)
            total_frames_emitted += 1
            if is_slate:
                if failsafe_active:
                    failsafe_frames_emitted += 1
                last_frame_digest = slate_digest
                last_frame_is_slate = True
                last_audio_max = 0
            else:
                anonymized_frames_emitted += 1
                last_frame_digest = hashlib.sha256(emit_frame).hexdigest()
                last_frame_is_slate = False
                last_audio_max = _audio_max_abs(emit_audio)

            # Immediately push telemetry on state transitions or every 50 ms
            if (failsafe_active != prev_failsafe) or (now - last_status_push >= 0.05):
                push_telemetry(running=True, now=now)
    finally:
        sink.close()
        delay_buffer.clear()
        push_telemetry(running=False, now=time.monotonic())
        try:
            liveness_read_conn.close()
        except Exception:
            pass
        try:
            status_write_conn.close()
        except Exception:
            pass
