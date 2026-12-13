"""Isolated Processor Worker OS process for live RTSP anonymization.

Security architecture (WF-25, T-14):
- ONLY this process opens `source_url` and ever sees raw video/audio.
- Every frame and audio slice MUST pass all enabled anonymization pipelines
  (`LiveVideoAdapter`, `LiveAudioAdapter`) before being sent over IPC to `Publisher`.
- If ANY enabled module fails or raises an exception, raw media is NEVER sent;
  instead a `fault` control message is sent to immediately trigger Fail-Safe.
- Zero unencrypted disk writes (NF-11): all decoding/processing runs in RAM/pipes.
"""

from __future__ import annotations

import os
import queue
import signal
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue as MPQueue
from multiprocessing.synchronize import Event as MPEvent

from live.buffer import ProcessedMediaUnit
from live.ffmpeg_io import DEFAULT_AUDIO_CHANNELS, DEFAULT_AUDIO_SAMPLE_RATE, create_media_source
from live.pipelines import LIVE_MASK_MARGIN_PCT, LiveAudioAdapter, LiveVideoAdapter


@dataclass(frozen=True)
class WorkerConfig:
    """Configuration passed exclusively to the isolated Processor Worker."""

    task_id: str
    source_url: str
    scope_face: bool = True
    scope_txt: bool = True
    scope_voice: bool = True
    reporter_face_embeddings: list[list[float]] | None = None
    reporter_voice_embedding: list[float] | None = None
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE
    channels: int = DEFAULT_AUDIO_CHANNELS
    buffer_seconds: float = 10.0
    margin_pct: float = LIVE_MASK_MARGIN_PCT
    audio_window_s: float | None = None


def _compute_audio_window_frames(config: WorkerConfig) -> int:
    if not config.scope_voice:
        return 1
    if config.audio_window_s is not None:
        return max(1, int(round(config.audio_window_s * config.fps)))
    # In production (10 s buffer), batch ~1.0 s audio windows for accurate ASR/diarization
    # while staying well within the 10 s delay buffer. For short-buffer tests, stream per frame.
    if config.buffer_seconds >= 3.0:
        return max(1, int(round(min(1.0, config.buffer_seconds * 0.2) * config.fps)))
    return 1


def _safe_put(q: MPQueue, item: tuple, stop_event: MPEvent, timeout: float = 0.2) -> bool:
    while not stop_event.is_set():
        try:
            q.put(item, timeout=timeout)
            return True
        except queue.Full:
            continue
        except (OSError, ValueError):
            return False
    return False


def worker_process_main(
    config: WorkerConfig,
    data_queue: MPQueue,
    stop_event: MPEvent,
    liveness_write_conn: Connection,
) -> None:
    """Entry point for the isolated Processor Worker OS process."""
    # Ignore SIGINT in child so parent controls graceful shutdown; SIGKILL still works immediately
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    source = None
    try:
        video_adapter = LiveVideoAdapter(
            fps=config.fps,
            scope_face=config.scope_face,
            scope_txt=config.scope_txt,
            reporter_face_embeddings=config.reporter_face_embeddings,
            margin_pct=config.margin_pct,
        )
        audio_adapter = LiveAudioAdapter(
            scope_voice=config.scope_voice,
            reporter_voice_embedding=config.reporter_voice_embedding,
            sample_rate=config.sample_rate,
        )
        source = create_media_source(
            source_url=config.source_url,
            width=config.width,
            height=config.height,
            fps=config.fps,
            sample_rate=config.sample_rate,
            channels=config.channels,
        )
    except Exception as exc:
        _safe_put(
            data_queue,
            ("fault", f"Błąd inicjalizacji modułu przetwarzania transmisji: {exc}"),
            stop_event,
        )
        try:
            liveness_write_conn.close()
        except Exception:
            pass
        return

    _safe_put(data_queue, ("ready", os.getpid()), stop_event)

    window_frames = _compute_audio_window_frames(config)
    pending_frames: list[tuple] = []
    last_hb = time.monotonic()

    try:
        while not stop_event.is_set():
            raw = source.read()
            if raw is None:
                if not stop_event.is_set():
                    _safe_put(
                        data_queue,
                        ("eof", "Utracono połączenie ze źródłem RTSP (koniec strumienia)."),
                        stop_event,
                    )
                break

            t0 = time.monotonic()
            # 1. Video anonymization (always runs before any IPC handoff)
            if config.scope_face or config.scope_txt:
                masked_bgr, vstats = video_adapter.process_frame(raw.frame_bgr)
            else:
                masked_bgr = raw.frame_bgr
                vstats = {"faces": 0, "plates": 0, "texts": 0}
            video_dt = time.monotonic() - t0

            pending_frames.append((raw, masked_bgr, vstats, video_dt))

            # Emit heartbeat while accumulating a multi-frame audio window
            now = time.monotonic()
            if now - last_hb >= 0.25:
                _safe_put(data_queue, ("heartbeat", now), stop_event)
                last_hb = now

            if len(pending_frames) < window_frames:
                continue

            # 2. Audio anonymization over synchronized window (exact length preserved)
            audio_t0 = time.monotonic()
            if config.scope_voice:
                joined_pcm = b"".join(item[0].audio_pcm16 for item in pending_frames)
                anon_pcm, words_removed = audio_adapter.process_pcm16(joined_pcm)
            else:
                anon_pcm = b"".join(item[0].audio_pcm16 for item in pending_frames)
                words_removed = 0
            audio_dt = time.monotonic() - audio_t0
            per_frame_audio_dt = audio_dt / float(len(pending_frames))

            # Slice anonymized audio back to exact per-frame byte boundaries
            offset = 0
            processed_ts = time.monotonic()
            for idx, (r_item, m_bgr, v_st, v_dt) in enumerate(pending_frames):
                seg_len = len(r_item.audio_pcm16)
                seg_audio = anon_pcm[offset : offset + seg_len]
                offset += seg_len
                if len(seg_audio) < seg_len:
                    seg_audio = seg_audio + bytes(seg_len - len(seg_audio))

                unit = ProcessedMediaUnit(
                    seq=r_item.seq,
                    source_ts=r_item.source_ts,
                    processed_ts=processed_ts,
                    frame_bgr=m_bgr.tobytes(),
                    audio_pcm16=seg_audio,
                    anonymized=True,
                    raw_bytes_in=r_item.raw_bytes_in,
                    faces=v_st["faces"],
                    plates=v_st["plates"],
                    texts=v_st["texts"],
                    words_removed=words_removed if idx == len(pending_frames) - 1 else 0,
                    processing_s=v_dt + per_frame_audio_dt,
                )
                if not _safe_put(data_queue, ("media", unit), stop_event):
                    break

            pending_frames.clear()
            last_hb = processed_ts

    except Exception as exc:
        # NEVER send raw frames on failure — immediately signal Fail-Safe
        _safe_put(
            data_queue,
            ("fault", f"Awaria procesu przetwarzania transmisji: {exc}"),
            stop_event,
        )
    finally:
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        try:
            liveness_write_conn.close()
        except Exception:
            pass
