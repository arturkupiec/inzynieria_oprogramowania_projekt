"""Tests for live RTSP proxy, audit log filtering, single/global stats, and UTF-8 BOM CSV export."""

from __future__ import annotations

import csv
import io
import uuid

import httpx

from app.models import TaskStats
from tests.conftest import ADMIN_CREDS, EDITOR_CREDS, login_as, make_valid_mp4


class _FakeLiveResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

    def json(self) -> dict:
        return self._payload


class _FakeAsyncClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url: str, json: dict | None = None):
        if url.endswith("/streams/start"):
            return _FakeLiveResponse(201, {"status": "running", "task_id": (json or {}).get("task_id")})
        if url.endswith("/stop"):
            return _FakeLiveResponse(
                200,
                {
                    "faces": 5,
                    "plates": 2,
                    "texts": 3,
                    "words_removed": 7,
                    "frames": 900,
                    "fps": 30.0,
                    "rtf": 0.95,
                    "bytes_in": 10_000_000,
                    "duration_s": 30,
                },
            )
        return _FakeLiveResponse(404, {})

    async def get(self, url: str):
        if url.endswith("/status"):
            return _FakeLiveResponse(
                200,
                {
                    "running": True,
                    "failsafe_active": True,
                    "failsafe_reason": "Worker timeout",
                    "latency_ms": 11200.0,
                    "fps": 29.8,
                    "buffer_fill_s": 10.0,
                },
            )
        return _FakeLiveResponse(404, {})


def test_live_proxy_and_audit_and_stats_and_csv(client, db_session, monkeypatch):
    monkeypatch.setattr("app.routers.live.httpx.AsyncClient", _FakeAsyncClient)

    login_as(client, EDITOR_CREDS)

    # Invalid source URL rejected
    r_bad = client.post(
        "/api/live/start",
        json={"source_url": "http://not-rtsp", "scope_face": True, "scope_txt": True, "scope_voice": True},
    )
    assert r_bad.status_code == 400

    # Start live RTSP stream
    r_start = client.post(
        "/api/live/start",
        json={
            "source_url": "rtsp://camera.local:554/stream1",
            "scope_face": True,
            "scope_txt": True,
            "scope_voice": True,
        },
    )
    assert r_start.status_code == 201
    live_tid = r_start.json()["task_id"]
    assert r_start.json()["output_rtsp_url"].startswith("rtsp://")

    # Status telemetry (triggers live_failsafe_triggered audit event)
    r_st = client.get(f"/api/live/{live_tid}/status")
    assert r_st.status_code == 200
    assert r_st.json()["failsafe_active"] is True
    assert r_st.json()["buffer_fill_s"] == 10.0

    # Stop live stream persists stats
    r_stop = client.post(f"/api/live/{live_tid}/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["status"] == "approved"

    # Also upload one file task so global stats include both file & live
    r_file = client.post(
        "/api/tasks",
        files={"file": ("clip.mp4", make_valid_mp4(duration_s=10.0), "video/mp4")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
    )
    assert r_file.status_code == 201
    file_tid = r_file.json()["id"]
    st_row = db_session.get(TaskStats, uuid.UUID(file_tid))
    assert st_row is not None
    st_row.faces = 3
    st_row.words_removed = 4
    st_row.frames = 300
    st_row.rtf = 1.2
    db_session.commit()

    # Single task stats (WF-30)
    r_single = client.get(f"/api/stats/tasks/{live_tid}")
    assert r_single.status_code == 200
    assert r_single.json()["faces"] == 5
    assert r_single.json()["words_removed"] == 7

    # Global stats (WF-31)
    r_glob = client.get("/api/stats/global")
    assert r_glob.status_code == 200
    g = r_glob.json()
    assert g["tasks_count"] == 2
    assert g["file_tasks"] == 1
    assert g["live_tasks"] == 1
    assert g["total_faces"] == 8
    assert g["total_words_removed"] == 11

    # CSV export UTF-8 BOM (WF-31)
    r_csv = client.get("/api/stats/global/export.csv")
    assert r_csv.status_code == 200
    assert r_csv.content.startswith(b"\xef\xbb\xbf")
    text = r_csv.content.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0][0] == "ID zadania"
    assert rows[-1][0] == "PODSUMOWANIE"
    assert len(rows) == 4  # header + 2 tasks + summary

    # Admin inspects audit log with filters
    client.post("/api/auth/logout")
    login_as(client, ADMIN_CREDS)
    r_audit = client.get("/api/audit", params={"task_id": live_tid})
    assert r_audit.status_code == 200
    actions = {item["action"] for item in r_audit.json()["items"]}
    assert {"live_started", "live_failsafe_triggered", "live_stopped"}.issubset(actions)
