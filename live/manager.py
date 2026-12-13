"""Two-process LiveStreamManager orchestrating Processor Worker and Publisher."""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue as MPQueue
from multiprocessing.synchronize import Event as MPEvent

from live.publisher import PublisherConfig, PublisherTelemetry, publisher_process_main
from live.schemas import StartStreamRequest, StartStreamResponse, StreamStatusResponse, TaskStatsResponse
from live.worker import WorkerConfig, worker_process_main
from shared.config import get_settings


class StreamAlreadyRunningError(RuntimeError):
    """Raised when starting a stream for a task_id that is already active."""


class StreamNotFoundError(KeyError):
    """Raised when querying or stopping an unknown task_id."""


@dataclass
class LiveSession:
    """Active two-process live RTSP session (Processor Worker + Publisher)."""

    task_id: str
    output_rtsp_url: str
    buffer_seconds: float
    max_latency_seconds: float
    width: int
    height: int
    fps: float
    worker_proc: mp.Process
    publisher_proc: mp.Process
    stop_event: MPEvent
    data_queue: MPQueue
    status_read_conn: Connection
    _telemetry: PublisherTelemetry
    _lock: threading.Lock
    _monitor_thread: threading.Thread
    _monitor_stop: threading.Event

    @property
    def worker_pid(self) -> int | None:
        return self.worker_proc.pid

    @property
    def publisher_pid(self) -> int | None:
        return self.publisher_proc.pid

    def telemetry(self) -> PublisherTelemetry:
        with self._lock:
            return PublisherTelemetry(**self._telemetry.__dict__)

    def status_response(self) -> StreamStatusResponse:
        t = self.telemetry()
        return StreamStatusResponse(
            task_id=self.task_id,
            running=t.running and self.publisher_proc.is_alive(),
            failsafe_active=t.failsafe_active,
            failsafe_reason=t.failsafe_reason,
            latency_ms=round(t.latency_ms, 2),
            fps=round(t.fps, 2),
            buffer_fill_s=round(t.buffer_fill_s, 3),
        )

    def stats_response(self) -> TaskStatsResponse:
        t = self.telemetry()
        return TaskStatsResponse(
            task_id=self.task_id,
            faces=t.faces,
            plates=t.plates,
            texts=t.texts,
            words_removed=t.words_removed,
            frames=t.frames,
            fps=round(t.fps, 2),
            rtf=round(t.rtf, 3),
            bytes_in=t.bytes_in,
            duration_s=t.duration_s,
        )

    def stop(self, timeout_s: float = 3.0) -> TaskStatsResponse:
        self.stop_event.set()
        for proc in (self.worker_proc, self.publisher_proc):
            if proc.is_alive():
                proc.join(timeout=timeout_s)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)

        # Drain any final telemetry pushed during publisher teardown
        self._drain_status_pipe(timeout_s=0.3)
        self._monitor_stop.set()
        if self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=1.0)
        try:
            self.status_read_conn.close()
        except Exception:
            pass
        try:
            self.data_queue.close()
            self.data_queue.cancel_join_thread()
        except Exception:
            pass

        with self._lock:
            self._telemetry.running = False
        return self.stats_response()

    def _drain_status_pipe(self, timeout_s: float = 0.2) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                if not self.status_read_conn.poll(0.02):
                    break
                snap = self.status_read_conn.recv()
                if isinstance(snap, PublisherTelemetry):
                    with self._lock:
                        self._telemetry = snap
            except (EOFError, OSError):
                break


class LiveStreamManager:
    """Thread-safe registry managing two-process live RTSP sessions."""

    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._sessions: dict[str, LiveSession] = {}
        self._finished_stats: dict[str, TaskStatsResponse] = {}

    def _resolve_output_url(self, task_id: str, requested: str | None) -> str:
        if requested:
            return requested
        base = get_settings().mediamtx_rtsp_url.rstrip("/")
        return f"{base}/live/{task_id}"

    def start_stream(self, req: StartStreamRequest) -> StartStreamResponse:
        settings = get_settings()
        buffer_s = (
            float(req.buffer_seconds)
            if req.buffer_seconds is not None
            else float(settings.live_buffer_seconds)
        )
        max_latency_s = (
            float(req.max_latency_seconds)
            if req.max_latency_seconds is not None
            else float(settings.live_max_latency_seconds)
        )
        if buffer_s > max_latency_s:
            raise ValueError(
                "Czas buforowania nie może przekraczać maksymalnego dopuszczalnego opóźnienia."
            )

        output_url = self._resolve_output_url(req.task_id, req.output_rtsp_url)

        with self._lock:
            existing = self._sessions.get(req.task_id)
            if existing is not None and existing.publisher_proc.is_alive():
                raise StreamAlreadyRunningError(
                    f"Transmisja dla zadania {req.task_id} jest już aktywna."
                )

            stop_event = self._ctx.Event()
            # Bounded queue prevents unbounded RAM usage if publisher lags
            max_q = max(16, int((max_latency_s + 2.0) * req.fps))
            data_queue = self._ctx.Queue(maxsize=min(max_q, 600))
            liveness_r, liveness_w = self._ctx.Pipe(duplex=False)
            status_r, status_w = self._ctx.Pipe(duplex=False)

            worker_cfg = WorkerConfig(
                task_id=req.task_id,
                source_url=req.source_url,
                scope_face=req.scope_face,
                scope_txt=req.scope_txt,
                scope_voice=req.scope_voice,
                reporter_face_embeddings=req.reporter_face_embeddings,
                reporter_voice_embedding=req.reporter_voice_embedding,
                width=req.width,
                height=req.height,
                fps=req.fps,
                buffer_seconds=buffer_s,
            )
            publisher_cfg = PublisherConfig(
                task_id=req.task_id,
                output_rtsp_url=output_url,
                width=req.width,
                height=req.height,
                fps=req.fps,
                buffer_seconds=buffer_s,
                max_latency_seconds=max_latency_s,
                heartbeat_timeout_s=req.heartbeat_timeout_s,
            )

            worker_proc = self._ctx.Process(
                target=worker_process_main,
                args=(worker_cfg, data_queue, stop_event, liveness_w),
                name=f"rw-live-worker-{req.task_id[:12]}",
                daemon=True,
            )
            publisher_proc = self._ctx.Process(
                target=publisher_process_main,
                args=(publisher_cfg, data_queue, stop_event, liveness_r, status_w),
                name=f"rw-live-pub-{req.task_id[:12]}",
                daemon=True,
            )

            worker_proc.start()
            # Close write end in parent before starting publisher so ONLY worker owns liveness_w
            liveness_w.close()

            publisher_proc.start()
            liveness_r.close()
            status_w.close()

            telemetry = PublisherTelemetry(task_id=req.task_id, running=True)
            session_lock = threading.Lock()
            monitor_stop = threading.Event()

            def _monitor() -> None:
                while not monitor_stop.is_set():
                    try:
                        if status_r.poll(0.05):
                            snap = status_r.recv()
                            if isinstance(snap, PublisherTelemetry):
                                with session_lock:
                                    session._telemetry = snap
                    except (EOFError, OSError):
                        with session_lock:
                            session._telemetry.running = False
                        break

            monitor_thread = threading.Thread(
                target=_monitor,
                name=f"rw-live-mon-{req.task_id[:12]}",
                daemon=True,
            )
            session = LiveSession(
                task_id=req.task_id,
                output_rtsp_url=output_url,
                buffer_seconds=buffer_s,
                max_latency_seconds=max_latency_s,
                width=req.width,
                height=req.height,
                fps=req.fps,
                worker_proc=worker_proc,
                publisher_proc=publisher_proc,
                stop_event=stop_event,
                data_queue=data_queue,
                status_read_conn=status_r,
                _telemetry=telemetry,
                _lock=session_lock,
                _monitor_thread=monitor_thread,
                _monitor_stop=monitor_stop,
            )
            monitor_thread.start()
            self._sessions[req.task_id] = session

        return StartStreamResponse(
            task_id=req.task_id,
            output_rtsp_url=output_url,
            status="running",
            buffer_seconds=buffer_s,
            max_latency_seconds=max_latency_s,
        )

    def get_session(self, task_id: str) -> LiveSession:
        with self._lock:
            session = self._sessions.get(task_id)
        if session is None:
            raise StreamNotFoundError(
                f"Nie znaleziono aktywnej transmisji dla zadania {task_id}."
            )
        return session

    def get_status(self, task_id: str) -> StreamStatusResponse:
        with self._lock:
            session = self._sessions.get(task_id)
            finished = self._finished_stats.get(task_id)
        if session is not None:
            return session.status_response()
        if finished is not None:
            return StreamStatusResponse(
                task_id=task_id,
                running=False,
                failsafe_active=False,
                failsafe_reason=None,
                latency_ms=0.0,
                fps=finished.fps,
                buffer_fill_s=0.0,
            )
        raise StreamNotFoundError(
            f"Nie znaleziono transmisji dla zadania {task_id}."
        )

    def stop_stream(self, task_id: str) -> TaskStatsResponse:
        with self._lock:
            session = self._sessions.pop(task_id, None)
            finished = self._finished_stats.get(task_id)
        if session is None:
            if finished is not None:
                return finished
            raise StreamNotFoundError(
                f"Nie znaleziono transmisji dla zadania {task_id}."
            )
        stats = session.stop()
        with self._lock:
            self._finished_stats[task_id] = stats
        return stats

    def list_statuses(self) -> list[StreamStatusResponse]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [s.status_response() for s in sessions]

    def shutdown_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            try:
                stats = session.stop()
                with self._lock:
                    self._finished_stats[session.task_id] = stats
            except Exception:
                pass
