"""FastAPI control plane contract tests for live/app.py (port 8080)."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from live.app import create_app


def test_health_endpoint() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["device"] in {"cpu", "cuda"}


def test_validation_errors_are_in_polish() -> None:
    with TestClient(create_app()) as client:
        # Invalid protocol
        r1 = client.post(
            "/streams/start",
            json={
                "task_id": "bad-proto",
                "source_url": "http://example.com/stream",
                "scope_face": True,
                "scope_txt": False,
                "scope_voice": False,
            },
        )
        assert r1.status_code == 400
        assert "rtsp" in r1.json()["detail"].lower()

        # No anonymization scope selected
        r2 = client.post(
            "/streams/start",
            json={
                "task_id": "no-scope",
                "source_url": "rtsp://mediamtx:8554/in/cam1",
                "scope_face": False,
                "scope_txt": False,
                "scope_voice": False,
            },
        )
        assert r2.status_code == 400
        assert "zakres" in r2.json()["detail"].lower()

        # Unknown stream status / stop -> 404
        r3 = client.get("/streams/does-not-exist/status")
        assert r3.status_code == 404
        assert "nie znaleziono" in r3.json()["detail"].lower()

        r4 = client.post("/streams/does-not-exist/stop")
        assert r4.status_code == 404


def test_start_status_stop_lifecycle_and_no_disk_writes(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path))

    with TestClient(create_app()) as client:
        start_resp = client.post(
            "/streams/start",
            json={
                "task_id": "api-live-1",
                "source_url": "synthetic://cam-api",
                "output_rtsp_url": "memory://out-api-1",
                "scope_face": True,
                "scope_txt": True,
                "scope_voice": True,
                "width": 320,
                "height": 180,
                "fps": 20.0,
                "buffer_seconds": 0.15,
                "max_latency_seconds": 5.0,
            },
        )
        assert start_resp.status_code == 201
        started = start_resp.json()
        assert started["task_id"] == "api-live-1"
        assert started["output_rtsp_url"] == "memory://out-api-1"
        assert started["status"] == "running"

        # Duplicate active stream rejected with 409
        dup = client.post(
            "/streams/start",
            json={
                "task_id": "api-live-1",
                "source_url": "synthetic://cam-api",
                "output_rtsp_url": "memory://out-api-1",
                "scope_face": True,
                "scope_txt": False,
                "scope_voice": False,
            },
        )
        assert dup.status_code == 409

        # Wait briefly for worker + publisher to process and emit anonymized media ticks
        deadline = time.monotonic() + 8.0
        status_body = None
        while time.monotonic() < deadline:
            s_resp = client.get("/streams/api-live-1/status")
            assert s_resp.status_code == 200
            status_body = s_resp.json()
            if status_body["fps"] > 0 and (
                status_body["latency_ms"] > 0 or status_body["buffer_fill_s"] > 0
            ):
                break
            time.sleep(0.1)

        assert status_body is not None
        assert set(status_body.keys()) == {
            "task_id",
            "running",
            "failsafe_active",
            "failsafe_reason",
            "latency_ms",
            "fps",
            "buffer_fill_s",
        }
        assert status_body["running"] is True
        assert status_body["failsafe_active"] is False
        assert status_body["latency_ms"] <= 5000.0

        stop_resp = client.post("/streams/api-live-1/stop")
        assert stop_resp.status_code == 200
        stats = stop_resp.json()
        for key in (
            "task_id",
            "faces",
            "plates",
            "texts",
            "words_removed",
            "frames",
            "fps",
            "rtf",
            "bytes_in",
            "duration_s",
        ):
            assert key in stats
        assert stats["frames"] > 0
        assert stats["bytes_in"] > 0

        # NF-11: zero unencrypted recordings written to STORAGE_ROOT
        assert list(tmp_path.rglob("*")) == []
