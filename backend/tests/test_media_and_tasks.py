"""Tests for media validation (T-03, T-04), AES-256-GCM storage (NF-11), review, corrections, Range preview, approve/result (T-12)."""

from __future__ import annotations

import uuid
from pathlib import Path

from app.models import EncryptedOriginal, SpeechSegment, Task, Track
from app.security import encrypt_text_field
from shared.config import get_settings
from shared.crypto import MAGIC_HEADER
from shared.enums import PiiType, SpeechAction, TaskStatus, TrackCategory, TrackSource
from shared.storage import preview_file_path
from tests.conftest import EDITOR_CREDS, login_as, make_valid_mp3, make_valid_mp4


def test_t03_content_validation_rejects_invalid_files(client, env_setup):
    login_as(client, EDITOR_CREDS)

    cases = [
        ("fake.mp4", b"To jest zwykly plik tekstowy udajacy MP4!", "nieobsługiwany format"),
        ("lowres.mp4", make_valid_mp4(width=854, height=480, fps=30.0, duration_s=10.0), "rozdzielczość"),
        ("toolong.mp4", make_valid_mp4(width=1280, height=720, fps=30.0, duration_s=1860.0), "30 minut"),
        ("highfps.mp4", make_valid_mp4(width=1280, height=720, fps=120.0, duration_s=10.0), "klatek na sekundę"),
        ("badcodec.mp4", make_valid_mp4(width=1280, height=720, video_fourcc=b"vp09"), "kodek wideo"),
        ("badaudio.mp4", make_valid_mp4(width=1280, height=720, audio_fourcc=b"Opus"), "kodek dźwięku"),
        ("corrupt.mp4", b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom\x00\x00\x00\xffmdat", "uszkodzony"),
    ]

    for fname, data, expected_sub in cases:
        resp = client.post(
            "/api/tasks",
            files={"file": (fname, data, "video/mp4")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
        assert resp.status_code == 400, f"{fname}: got {resp.status_code} {resp.text}"
        assert expected_sub in resp.json()["detail"].lower(), f"{fname}: {resp.json()['detail']}"

    # Verify zero leftover encrypted originals from rejected uploads
    originals_dir = env_setup["storage_dir"] / "originals"
    assert list(originals_dir.glob("*")) == []


def test_t04_mp3_disables_face_and_txt_and_validates_scope(client):
    login_as(client, EDITOR_CREDS)
    mp3_bytes = make_valid_mp3(duration_s=12.0)

    # Even if client passes scope_face=true, scope_txt=true, backend enforces FACE=False, TXT=False for MP3
    r_ok = client.post(
        "/api/tasks",
        files={"file": ("wywiad.mp3", mp3_bytes, "audio/mpeg")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
    )
    assert r_ok.status_code == 201, r_ok.text
    body = r_ok.json()
    assert body["media_format"] == "mp3"
    assert body["scope_face"] is False
    assert body["scope_txt"] is False
    assert body["scope_voice"] is True

    # MP3 with scope_voice=false -> 400
    r_bad = client.post(
        "/api/tasks",
        files={"file": ("wywiad.mp3", mp3_bytes, "audio/mpeg")},
        data={"scope_face": "true", "scope_txt": "false", "scope_voice": "false"},
    )
    assert r_bad.status_code == 400

    # Video with no scope -> 400
    r_none = client.post(
        "/api/tasks",
        files={"file": ("clip.mp4", make_valid_mp4(), "video/mp4")},
        data={"scope_face": "false", "scope_txt": "false", "scope_voice": "false"},
    )
    assert r_none.status_code == 400


def test_upload_mov_and_encryption_at_rest_and_retention_shortening(client, db_session, env_setup):
    login_as(client, EDITOR_CREDS)
    mov_bytes = make_valid_mp4(
        width=3840, height=2160, fps=60.0, duration_s=15.0, video_fourcc=b"hvc1", major_brand=b"qt  "
    )

    # Cannot exceed default retention (86400s)
    r_too_long_ret = client.post(
        "/api/tasks",
        files={"file": ("4k.mov", mov_bytes, "video/quicktime")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true", "retention_s": "90000"},
    )
    assert r_too_long_ret.status_code == 400

    # Shortening retention to 60s succeeds
    r_ok = client.post(
        "/api/tasks",
        files={"file": ("4k.mov", mov_bytes, "video/quicktime")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true", "retention_s": "60"},
    )
    assert r_ok.status_code == 201, r_ok.text
    tid = r_ok.json()["id"]
    assert r_ok.json()["media_format"] == "mov"
    assert r_ok.json()["video_codec"] == "hevc"
    assert r_ok.json()["retention_s"] == 60

    # NF-11: file on disk is strictly AES-256-GCM encrypted (starts with RWENC001, does not contain plaintext header)
    orig = db_session.get(EncryptedOriginal, uuid.UUID(tid))
    assert orig is not None
    enc_bytes = Path(orig.path).read_bytes()
    assert enc_bytes.startswith(MAGIC_HEADER)
    assert b"ftypqt" not in enc_bytes

    task = db_session.get(Task, uuid.UUID(tid))
    assert task is not None and task.processing_wrapped_key is not None


def test_t12_review_preview_range_corrections_approve_and_result(client, db_session, env_setup):
    login_as(client, EDITOR_CREDS)
    mp4_bytes = make_valid_mp4(width=1920, height=1080, fps=30.0, duration_s=20.0)

    r_create = client.post(
        "/api/tasks",
        files={"file": ("reportaz.mp4", mp4_bytes, "video/mp4")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
    )
    assert r_create.status_code == 201
    tid = uuid.UUID(r_create.json()["id"])

    # Cannot download result before approval (WF-23 / T-12)
    assert client.get(f"/api/tasks/{tid}/result").status_code == 409

    # Simulate worker finishing preview -> status REVIEW + Track + encrypted SpeechSegment + preview file
    settings = get_settings()
    task = db_session.get(Task, tid)
    assert task is not None
    task.status = TaskStatus.REVIEW
    task.progress_pct = 100

    track = Track(
        task_id=tid,
        category=TrackCategory.FACE,
        pseudonym="Osoba 1",
        is_reporter=False,
        boxes=[[0, 100, 100, 80, 80], [1, 102, 100, 80, 80]],
        source=TrackSource.AUTO,
        enabled=True,
    )
    seg = SpeechSegment(
        task_id=tid,
        speaker="Osoba 1",
        start_ms=1000,
        end_ms=2500,
        text_encrypted=encrypt_text_field("Nazywam się Jan Kowalski", settings.server_master_key),
        pii_type=PiiType.PERSON_NAME,
        action=SpeechAction.BEEP,
        source=TrackSource.AUTO,
        is_reporter=False,
    )
    db_session.add(track)
    db_session.add(seg)
    db_session.commit()

    prev_path = preview_file_path(str(tid), "mp4", root=settings.storage_root)
    prev_payload = b"PREVIEW_VIDEO_BYTES_" * 100
    prev_path.write_bytes(prev_payload)

    # Review decrypts speech text
    rev = client.get(f"/api/tasks/{tid}/review")
    assert rev.status_code == 200
    rev_data = rev.json()
    assert len(rev_data["tracks"]) == 1
    assert rev_data["speech_segments"][0]["text"] == "Nazywam się Jan Kowalski"

    # Preview supports HTTP Range (206 Partial Content)
    r_range = client.get(f"/api/tasks/{tid}/preview", headers={"Range": "bytes=0-19"})
    assert r_range.status_code == 206
    assert r_range.headers["content-range"] == f"bytes 0-19/{len(prev_payload)}"
    assert r_range.content == prev_payload[:20]

    # Corrections: disable auto track, add manual track, toggle speech action, add manual beep
    corr = client.post(
        f"/api/tasks/{tid}/corrections",
        json={
            "disabled_track_ids": [str(track.id)],
            "manual_tracks": [{"category": "face", "frame": 5, "x": 200, "y": 150, "w": 90, "h": 90}],
            "speech_updates": [{"segment_id": str(seg.id), "action": "keep"}],
            "manual_speech_beeps": [{"start_ms": 3000, "end_ms": 4200}],
        },
    )
    assert corr.status_code == 200
    corr_data = corr.json()
    tracks_by_id = {t["id"]: t for t in corr_data["tracks"]}
    assert tracks_by_id[str(track.id)]["enabled"] is False
    assert any(t["source"] == "manual" for t in corr_data["tracks"])
    assert any(s["id"] == str(seg.id) and s["action"] == "keep" for s in corr_data["speech_segments"])
    assert any(s["source"] == "manual" and s["action"] == "beep" for s in corr_data["speech_segments"])

    # Still 409 before approval
    assert client.get(f"/api/tasks/{tid}/result").status_code == 409

    # Approve -> 202 (and finalized in local test mode)
    appr = client.post(f"/api/tasks/{tid}/approve")
    assert appr.status_code == 202
    assert appr.json()["status"] == "approved"
    assert appr.json()["has_result"] is True

    # processing_wrapped_key wiped to NULL and delete_at set
    db_session.expire_all()
    task_after = db_session.get(Task, tid)
    orig_after = db_session.get(EncryptedOriginal, tid)
    assert task_after is not None and task_after.processing_wrapped_key is None
    assert orig_after is not None and orig_after.delete_at is not None

    # Result download now works (200)
    res = client.get(f"/api/tasks/{tid}/result")
    assert res.status_code == 200
    assert res.content == prev_payload

    # Delete task removes output & record
    del_resp = client.delete(f"/api/tasks/{tid}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/tasks/{tid}").status_code == 404


def test_create_new_version_from_approved_task_and_retention_expiry(client, db_session, env_setup):
    login_as(client, EDITOR_CREDS)
    mp4_bytes = make_valid_mp4(width=1280, height=720, fps=25.0, duration_s=10.0)
    r_create = client.post(
        "/api/tasks",
        files={"file": ("wersje.mp4", mp4_bytes, "video/mp4")},
        data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
    )
    assert r_create.status_code == 201
    tid = uuid.UUID(r_create.json()["id"])

    settings = get_settings()
    task = db_session.get(Task, tid)
    assert task is not None
    task.status = TaskStatus.REVIEW
    task.progress_pct = 100
    db_session.add(
        Track(
            task_id=tid,
            category=TrackCategory.FACE,
            pseudonym="Osoba 1",
            is_reporter=False,
            boxes=[[0, 20, 20, 60, 60]],
            source=TrackSource.AUTO,
            enabled=True,
        )
    )
    db_session.commit()

    prev_path = preview_file_path(str(tid), "mp4", root=settings.storage_root)
    prev_path.write_bytes(b"PREVIEW_BYTES_" * 20)

    appr = client.post(f"/api/tasks/{tid}/approve")
    assert appr.status_code == 202
    assert appr.json()["status"] == "approved"

    # Create new editable version from approved task
    r_ver = client.post(f"/api/tasks/{tid}/new-version")
    assert r_ver.status_code == 201, r_ver.text
    new_id = r_ver.json()["id"]
    assert new_id != str(tid)
    assert r_ver.json()["status"] == "review"
    assert r_ver.json()["original_deleted"] is False

    # New version has copied tracks and allows corrections + approval
    r_rev = client.get(f"/api/tasks/{new_id}/review")
    assert r_rev.status_code == 200
    assert len(r_rev.json()["tracks"]) == 1
    assert r_rev.json()["preview_version"] > 0

    r_corr = client.post(
        f"/api/tasks/{new_id}/corrections",
        json={"disabled_track_ids": [r_rev.json()["tracks"][0]["id"]]},
    )
    assert r_corr.status_code == 200
    assert r_corr.json()["tracks"][0]["enabled"] is False

    # Expired original blocks new-version with 410 Gone
    orig = db_session.get(EncryptedOriginal, tid)
    assert orig is not None
    orig.delete_at = 1
    db_session.commit()
    r_expired = client.post(f"/api/tasks/{tid}/new-version")
    assert r_expired.status_code == 410
