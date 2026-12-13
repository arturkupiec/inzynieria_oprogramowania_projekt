"""Backend acceptance tests covering T-01, T-02, T-03, T-04, T-12, T-15, T-16, T-17, T-20,
immutable audit log (WF-27), RBAC matrix (WF-03), session timeout (WF-04), reporter RODO Art. 9
biometric profile (WF-05, NF-20), and single/global statistics + UTF-8 BOM CSV export (WF-30, WF-31).
"""

from __future__ import annotations

import csv
import hashlib
import io
import time
import uuid
from pathlib import Path

import pyotp
import pytest
from sqlalchemy import select
from sqlalchemy.exc import DatabaseError

from app.models import AuditEvent, EncryptedOriginal, SpeechSegment, Task, Track, UserSession
from app.security import encrypt_text_field
from app.tasks import finalize_preview, mark_failed, run_retention_sweep_once
from shared.crypto import MAGIC_HEADER
from shared.enums import SpeechAction, TaskStatus, TrackCategory, TrackSource
from shared.storage import output_file_path, preview_file_path
from tests.conftest import REPO_ROOT, BackendTestHarness
from tests.fixtures.generate_samples import SampleSuite


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _totp_now(secret: str) -> str:
    return pyotp.TOTP(secret).now()


def _wrong_totp(secret: str) -> str:
    valid = _totp_now(secret)
    return "000000" if valid != "000000" else "999999"


def _login_as(harness: BackendTestHarness, role_key: str) -> dict:
    acct = harness.accounts[role_key]
    harness.client.cookies.clear()
    res = harness.client.post(
        "/api/auth/login",
        json={
            "login": acct["login"],
            "password": acct["password"],
            "totp_code": _totp_now(acct["totp_secret"]),
        },
    )
    assert res.status_code == 200, f"Login failed for {role_key}: {res.text}"
    return res.json()


def _simulate_workers_finished_preview(
    harness: BackendTestHarness,
    task_id: str,
    preview_bytes: bytes,
    *,
    faces: int = 3,
    plates: int = 1,
    texts: int = 2,
    words_removed: int = 5,
    frames: int = 50,
    fps: float = 25.0,
) -> tuple[str, str]:
    """Insert synthetic auto Track + SpeechSegment rows and run `backend.finalize_preview`."""
    tid = uuid.UUID(task_id)
    work_video = harness.storage_root / "work" / task_id / "video_anon.mp4"
    work_video.parent.mkdir(parents=True, exist_ok=True)
    work_video.write_bytes(preview_bytes)

    master_key = harness.client.app and b"R" * 32
    with harness.session_factory() as db:
        false_positive_track = Track(
            task_id=tid,
            category=TrackCategory.TEXT,
            pseudonym="Tekst 1",
            is_reporter=False,
            boxes=[[0, 90, 590, 460, 54], [1, 90, 590, 460, 54]],
            source=TrackSource.AUTO,
            enabled=True,
        )
        speech_seg = SpeechSegment(
            task_id=tid,
            speaker="Osoba 1",
            start_ms=400,
            end_ms=1400,
            text_encrypted=encrypt_text_field("Jan Kowalski PESEL 85051412356", master_key),
            pii_type="pesel",
            action=SpeechAction.BEEP,
            source=TrackSource.AUTO,
            is_reporter=False,
        )
        db.add_all([false_positive_track, speech_seg])
        db.commit()
        fp_track_id = str(false_positive_track.id)
        seg_id = str(speech_seg.id)

    finalize_preview(
        results=[
            {
                "task_id": task_id,
                "video_path": str(work_video),
                "faces": faces,
                "plates": plates,
                "texts": texts,
                "frames": frames,
                "fps": fps,
                "processing_s": 1.2,
            },
            {
                "task_id": task_id,
                "audio_path": "",
                "words_removed": words_removed,
                "processing_s": 0.9,
            },
        ],
        task_id=task_id,
    )
    return fp_track_id, seg_id


# ---------------------------------------------------------------------------
# T-01: 2FA TOTP mandatory login (WF-01)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
@pytest.mark.security
def test_t01_login_requires_valid_totp_session_not_created_otherwise(
    backend_harness: BackendTestHarness,
) -> None:
    """T-01 (WF-01): Logowanie poprawnym hasłem bez kodu TOTP oraz z błędnym kodem -> sesja nie powstaje."""
    acct = backend_harness.accounts["editor"]
    client = backend_harness.client

    # 1. Missing TOTP field
    res_missing = client.post(
        "/api/auth/login",
        json={"login": acct["login"], "password": acct["password"]},
    )
    assert res_missing.status_code in (401, 422)
    assert "rw_session" not in client.cookies
    assert client.get("/api/auth/me").status_code == 401

    # 2. Empty TOTP code
    res_empty = client.post(
        "/api/auth/login",
        json={"login": acct["login"], "password": acct["password"], "totp_code": ""},
    )
    assert res_empty.status_code in (401, 422)
    assert "rw_session" not in client.cookies

    # 3. Valid login + valid password + WRONG 6-digit TOTP code -> 401, zero session rows in DB
    res_wrong = client.post(
        "/api/auth/login",
        json={
            "login": acct["login"],
            "password": acct["password"],
            "totp_code": _wrong_totp(acct["totp_secret"]),
        },
    )
    assert res_wrong.status_code == 401
    assert "rw_session" not in res_wrong.cookies
    assert client.get("/api/auth/me").status_code == 401

    with backend_harness.session_factory() as db:
        active_sessions = db.scalars(select(UserSession)).all()
        assert len(active_sessions) == 0

    # 4. Valid login + valid password + VALID 6-digit TOTP -> 200 + HttpOnly SameSite=Strict cookie
    res_ok = client.post(
        "/api/auth/login",
        json={
            "login": acct["login"],
            "password": acct["password"],
            "totp_code": _totp_now(acct["totp_secret"]),
        },
    )
    assert res_ok.status_code == 200
    set_cookie_hdr = res_ok.headers.get("set-cookie", "").lower()
    assert "rw_session=" in set_cookie_hdr
    assert "httponly" in set_cookie_hdr
    assert "samesite=strict" in set_cookie_hdr
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["login"] == acct["login"]
    assert me.json()["role"] == "editor"


# ---------------------------------------------------------------------------
# T-02: Account lockout for 15 minutes after 5 failed login attempts (WF-02)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
@pytest.mark.security
def test_t02_five_failed_logins_lock_account_for_15_minutes(
    backend_harness: BackendTestHarness,
) -> None:
    """T-02 (WF-02): Pięć błędnych prób logowania -> konto zablokowane na 15 minut (HTTP 423)."""
    client = backend_harness.client
    acct = backend_harness.accounts["editor"]

    statuses: list[int] = []
    for attempt in range(1, 6):
        res = client.post(
            "/api/auth/login",
            json={
                "login": acct["login"],
                "password": f"BledneHaslo#{attempt}",
                "totp_code": _totp_now(acct["totp_secret"]),
            },
        )
        statuses.append(res.status_code)

    # Attempts 1..4 fail with 401; 5th attempt triggers lockout (423 or locks for subsequent call)
    assert all(code in (401, 423) for code in statuses)

    # Subsequent login EVEN WITH VALID PASSWORD AND VALID TOTP must be rejected with 423 Locked!
    t_now = int(time.time())
    res_locked = client.post(
        "/api/auth/login",
        json={
            "login": acct["login"],
            "password": acct["password"],
            "totp_code": _totp_now(acct["totp_secret"]),
        },
    )
    assert res_locked.status_code == 423
    assert "15" in res_locked.json()["detail"] or "zablokowane" in res_locked.json()["detail"].lower()

    # Verify locked_until ~ now + 900s (15 min) and account_locked event in audit_events
    _login_as(backend_harness, "admin")
    users = client.get("/api/users").json()
    editor_row = next(u for u in users if u["login"] == acct["login"])
    assert editor_row["locked_until"] is not None
    assert 840 <= (editor_row["locked_until"] - t_now) <= 960

    audit_res = client.get("/api/audit", params={"action": "account_locked"})
    assert audit_res.status_code == 200
    assert audit_res.json()["total"] >= 1


# ---------------------------------------------------------------------------
# T-03: Content-based validation rejecting text-as-mp4, >30 min, and 480p (WF-07)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
def test_t03_rejects_text_file_with_mp4_ext_31min_file_and_480p_file(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-03 (WF-07): Plik tekstowy z rozszerzeniem .mp4, plik 31 min, plik 480p -> odrzucone z przyczyną."""
    _login_as(backend_harness, "editor")
    client = backend_harness.client

    cases = [
        ("fake_text_as_mp4.mp4", sample_suite.invalid_text_as_mp4, ("format", "mp4", "zawartości")),
        ("too_long_31min.mp4", sample_suite.invalid_31min_mp4, ("30 minut", "1800", "czas trwania")),
        ("too_low_res_480p.mp4", sample_suite.invalid_480p_mp4, ("rozdzielczość", "720", "1280")),
    ]

    for upload_name, file_path, expected_keywords in cases:
        with open(file_path, "rb") as fh:
            res = client.post(
                "/api/tasks",
                files={"file": (upload_name, fh, "video/mp4")},
                data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
            )
        assert res.status_code == 400, f"{upload_name} must be rejected with 400, got {res.status_code}: {res.text}"
        detail = res.json().get("detail", "")
        assert detail, f"Missing Polish rejection message for {upload_name}"
        assert any(kw.lower() in detail.lower() for kw in expected_keywords), (
            f"Unexpected message for {upload_name}: {detail}"
        )

    # Zero leftover files in originals/ after rejected uploads
    originals_dir = backend_harness.storage_root / "originals"
    assert list(originals_dir.glob("*")) == []


# ---------------------------------------------------------------------------
# T-04: MP3 upload disables FACE and TXT scopes (WF-08)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
def test_t04_mp3_upload_deactivates_face_and_txt_options(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-04 (WF-08): Przesłanie pliku MP3 -> opcje FACE i TXT nieaktywne."""
    _login_as(backend_harness, "editor")
    client = backend_harness.client

    # 1. Submitting MP3 with FACE=true, TXT=true, VOICE=true forces FACE=false, TXT=false
    with open(sample_suite.valid_mp3, "rb") as fh:
        res = client.post(
            "/api/tasks",
            files={"file": ("wywiad_audio.mp3", fh, "audio/mpeg")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["media_format"] == "mp3"
    assert body["scope_face"] is False
    assert body["scope_txt"] is False
    assert body["scope_voice"] is True

    # 2. Submitting MP3 with VOICE=false must fail validation because FACE & TXT are inactive
    with open(sample_suite.valid_mp3, "rb") as fh:
        res_no_voice = client.post(
            "/api/tasks",
            files={"file": ("wywiad_audio.mp3", fh, "audio/mpeg")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "false"},
        )
    assert res_no_voice.status_code == 400
    assert "mp3" in res_no_voice.json()["detail"].lower()


# ---------------------------------------------------------------------------
# T-12: Editor review corrections + download blocked before approval (WF-22, WF-23)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
def test_t12_editor_adds_manual_mask_disables_false_mask_and_approves(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-12 (WF-22, WF-23): Redaktor dodaje maskę pominiętej twarzy, usuwa błędną maskę i zatwierdza;
    przed zatwierdzeniem pobranie wyniku jest niemożliwe (HTTP 409)."""
    _login_as(backend_harness, "editor")
    client = backend_harness.client
    mp4_bytes = sample_suite.valid_mp4_720p.read_bytes()

    with open(sample_suite.valid_mp4_720p, "rb") as fh:
        create_res = client.post(
            "/api/tasks",
            files={"file": ("reportaz_720p.mp4", fh, "video/mp4")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    assert create_res.status_code == 201, create_res.text
    task_id = create_res.json()["id"]

    # Download while `queued` -> strictly forbidden (409)
    assert client.get(f"/api/tasks/{task_id}/result").status_code == 409

    # Simulate preview completion -> status `review`
    fp_track_id, seg_id = _simulate_workers_finished_preview(backend_harness, task_id, mp4_bytes)

    # Download while `review` (still unapproved!) -> strictly forbidden (409)
    res_before_approve = client.get(f"/api/tasks/{task_id}/result")
    assert res_before_approve.status_code == 409

    # Stream preview with HTTP Range support (WF-21)
    range_res = client.get(f"/api/tasks/{task_id}/preview", headers={"Range": "bytes=0-63"})
    assert range_res.status_code == 206
    assert len(range_res.content) == 64

    # Apply editor corrections: disable false-positive mask, add manual face mask, add manual beep
    corr_res = client.post(
        f"/api/tasks/{task_id}/corrections",
        json={
            "disabled_track_ids": [fp_track_id],
            "manual_tracks": [{"category": "face", "frame": 3, "x": 510, "y": 210, "w": 130, "h": 155}],
            "speech_updates": [{"segment_id": seg_id, "action": "beep"}],
            "manual_speech_beeps": [{"start_ms": 1500, "end_ms": 1900}],
        },
    )
    assert corr_res.status_code == 200, corr_res.text
    review_data = corr_res.json()

    tracks_by_id = {t["id"]: t for t in review_data["tracks"]}
    assert tracks_by_id[fp_track_id]["enabled"] is False
    manual_tracks = [t for t in review_data["tracks"] if t["source"] == "manual" and t["category"] == "face"]
    assert len(manual_tracks) == 1
    assert manual_tracks[0]["enabled"] is True
    assert manual_tracks[0]["boxes"][0] == [3, 510, 210, 130, 155]
    assert any(s["source"] == "manual" and s["action"] == "beep" for s in review_data["speech_segments"])

    # Approve task -> final output generated, status becomes `approved`, download now succeeds (200)
    approve_res = client.post(f"/api/tasks/{task_id}/approve")
    assert approve_res.status_code == 202, approve_res.text
    assert approve_res.json()["status"] == "approved"

    dl_res = client.get(f"/api/tasks/{task_id}/result")
    assert dl_res.status_code == 200
    assert len(dl_res.content) > 0


# ---------------------------------------------------------------------------
# T-15: Controlled original restoration — Editor denied, Restorer verified by SHA-256 + Audit (WF-26, WF-27)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
@pytest.mark.security
def test_t15_original_restore_denied_for_editor_allowed_for_restorer_with_sha256_and_audit(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-15 (WF-26, WF-27): Próba odtworzenia oryginału przez Redaktora (odmowa 403) i przez
    Uprawnionego (plik o sumie SHA-256 zgodnej z oryginałem + wpis w dzienniku audytu)."""
    client = backend_harness.client
    raw_bytes = sample_suite.valid_mp4_720p.read_bytes()
    expected_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    _login_as(backend_harness, "editor")
    with open(sample_suite.valid_mp4_720p, "rb") as fh:
        up = client.post(
            "/api/tasks",
            files={"file": ("oryginal_test_t15.mp4", fh, "video/mp4")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    assert up.status_code == 201
    task_id = up.json()["id"]

    # 1. Editor attempts restoration -> 403 Forbidden
    editor_totp = _totp_now(backend_harness.accounts["editor"]["totp_secret"])
    res_editor_list = client.get("/api/restore/tasks")
    assert res_editor_list.status_code == 403
    res_editor_restore = client.post(
        f"/api/restore/{task_id}",
        json={"key_password": backend_harness.restorer_key_password, "totp_code": editor_totp},
    )
    assert res_editor_restore.status_code == 403

    # 2. Admin attempts restoration -> 403 Forbidden (only Restorer has permission!)
    _login_as(backend_harness, "admin")
    admin_totp = _totp_now(backend_harness.accounts["admin"]["totp_secret"])
    res_admin_restore = client.post(
        f"/api/restore/{task_id}",
        json={"key_password": backend_harness.restorer_key_password, "totp_code": admin_totp},
    )
    assert res_admin_restore.status_code == 403

    # 3. Restorer with WRONG key_password -> 403 Forbidden + `original_restore_denied` audit entry
    _login_as(backend_harness, "restorer")
    restorer_secret = backend_harness.accounts["restorer"]["totp_secret"]
    res_wrong_key = client.post(
        f"/api/restore/{task_id}",
        json={"key_password": "BledneHasloKlucza123!", "totp_code": _totp_now(restorer_secret)},
    )
    assert res_wrong_key.status_code == 403

    # 4. Restorer with VALID key_password + fresh TOTP -> 200 OK + exact SHA-256 match
    restorable = client.get("/api/restore/tasks")
    assert restorable.status_code == 200
    assert any(item["task_id"] == task_id for item in restorable.json())

    res_ok = client.post(
        f"/api/restore/{task_id}",
        json={
            "key_password": backend_harness.restorer_key_password,
            "totp_code": _totp_now(restorer_secret),
        },
    )
    assert res_ok.status_code == 200, res_ok.text
    assert res_ok.headers.get("X-Content-SHA256") == expected_sha256
    assert hashlib.sha256(res_ok.content).hexdigest() == expected_sha256
    assert res_ok.content == raw_bytes

    # 5. Audit log contains both `original_restore_denied` and `original_restored`
    audit_items = client.get("/api/audit", params={"task_id": task_id}).json()["items"]
    actions = [ev["action"] for ev in audit_items]
    assert "original_restore_denied" in actions
    assert "original_restored" in actions


# ---------------------------------------------------------------------------
# T-16: 5-second retention crypto-shredding removes original, key & intermediate data (WF-29)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
@pytest.mark.security
def test_t16_short_5s_retention_crypto_shreds_original_and_blocks_restore(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-16 (WF-29): Retencja 5 s, sprawdzenie magazynu po 1 min -> oryginał, klucz i dane
    pośrednie usunięte, oznaczenie 'Oryginał usunięty', odtworzenie niemożliwe (HTTP 410)."""
    client = backend_harness.client
    mp4_bytes = sample_suite.valid_mp4_720p.read_bytes()

    _login_as(backend_harness, "editor")
    with open(sample_suite.valid_mp4_720p, "rb") as fh:
        up = client.post(
            "/api/tasks",
            files={"file": ("krotka_retencja.mp4", fh, "video/mp4")},
            data={
                "scope_face": "true",
                "scope_txt": "true",
                "scope_voice": "true",
                "retention_s": "5",
            },
        )
    assert up.status_code == 201
    task_id = up.json()["id"]
    tid = uuid.UUID(task_id)

    _simulate_workers_finished_preview(backend_harness, task_id, mp4_bytes)
    assert client.post(f"/api/tasks/{task_id}/approve").status_code == 202

    enc_file = backend_harness.storage_root / "originals" / f"{task_id}.enc"
    prev_file = preview_file_path(task_id, "mp4", root=backend_harness.storage_root)
    out_file = output_file_path(task_id, "mp4", root=backend_harness.storage_root)
    assert enc_file.exists()
    assert out_file.exists()

    # Simulate 60 seconds elapsed (> 5 s retention window) and execute retention sweep
    with backend_harness.session_factory() as db:
        orig = db.get(EncryptedOriginal, tid)
        assert orig is not None and orig.delete_at is not None
        orig.delete_at = int(time.time()) - 55
        db.commit()

        purged_count = run_retention_sweep_once(db, storage_root=backend_harness.storage_root)
        assert purged_count == 1

        assert db.get(EncryptedOriginal, tid) is None
        assert db.scalars(select(Track).where(Track.task_id == tid)).all() == []
        assert db.scalars(select(SpeechSegment).where(SpeechSegment.task_id == tid)).all() == []
        refreshed_task = db.get(Task, tid)
        assert refreshed_task is not None
        assert refreshed_task.original_deleted is True
        assert refreshed_task.processing_wrapped_key is None

    assert not enc_file.exists()
    assert not prev_file.exists()
    # Final anonymized output remains available for the editor until deleted
    assert out_file.exists()

    task_view = client.get(f"/api/tasks/{task_id}").json()
    assert task_view["original_deleted"] is True

    # Restorer attempt after retention expiry -> 410 Gone
    _login_as(backend_harness, "restorer")
    restorer_secret = backend_harness.accounts["restorer"]["totp_secret"]
    res_expired = client.post(
        f"/api/restore/{task_id}",
        json={
            "key_password": backend_harness.restorer_key_password,
            "totp_code": _totp_now(restorer_secret),
        },
    )
    assert res_expired.status_code == 410

    audit_purge = client.get("/api/audit", params={"action": "retention_purged", "task_id": task_id})
    assert audit_purge.status_code == 200
    assert audit_purge.json()["total"] == 1


# ---------------------------------------------------------------------------
# T-17: Disk scan after processing finds zero unencrypted original copies (NF-11)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
@pytest.mark.security
def test_t17_disk_scan_contains_zero_plaintext_copies_of_original(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-17 (NF-11): Przeszukanie dysku serwera po zakończeniu przetwarzania -> brak niezaszyfrowanych kopii."""
    _login_as(backend_harness, "editor")
    client = backend_harness.client

    plaintext_bytes = sample_suite.valid_mp4_720p.read_bytes()
    plaintext_sha256 = hashlib.sha256(plaintext_bytes).hexdigest()
    # Distinct anonymized preview payload so preview/output differs from original
    anon_preview_bytes = sample_suite.valid_mp4_1080p.read_bytes()

    with open(sample_suite.valid_mp4_720p, "rb") as fh:
        up = client.post(
            "/api/tasks",
            files={"file": ("poufny_material_t17.mp4", fh, "video/mp4")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    assert up.status_code == 201
    task_id = up.json()["id"]

    _simulate_workers_finished_preview(backend_harness, task_id, anon_preview_bytes)
    assert client.post(f"/api/tasks/{task_id}/approve").status_code == 202

    # Ephemeral work/ directory must be completely empty after processing
    work_root = backend_harness.storage_root / "work"
    leftover_work_files = [p for p in work_root.rglob("*") if p.is_file()]
    assert leftover_work_files == []

    # Scan every single file under STORAGE_ROOT: none may match plaintext SHA-256 or ISO-BMFF ftyp in originals/
    all_files = [p for p in backend_harness.storage_root.rglob("*") if p.is_file()]
    assert len(all_files) >= 2  # encrypted original + anonymized output
    for fpath in all_files:
        data = fpath.read_bytes()
        assert hashlib.sha256(data).hexdigest() != plaintext_sha256, (
            f"Plaintext original copy found on disk at {fpath}!"
        )
        if fpath.parent.name == "originals":
            assert data.startswith(MAGIC_HEADER), "Encrypted original must use RWENC001 AES-256-GCM format"
            assert b"ftypisom" not in data, "ISO-BMFF plaintext header leaked inside encrypted original!"


# ---------------------------------------------------------------------------
# T-20: Corrupted file task alongside valid task does not disrupt service or sibling task (NF-15)
# ---------------------------------------------------------------------------


@pytest.mark.acceptance
@pytest.mark.backend
def test_t20_corrupted_file_beside_valid_task_isolated_without_service_disruption(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """T-20 (NF-15): Zadanie z uszkodzonym plikiem obok poprawnego zadania -> poprawne zadanie
    zakończone, dla uszkodzonego czytelny komunikat o błędzie, 0 restartów usługi."""
    _login_as(backend_harness, "editor")
    client = backend_harness.client

    # 1. Severely corrupted container rejected at ingress with Polish 400 error
    with open(sample_suite.corrupted_mp4, "rb") as fh:
        bad_ingress = client.post(
            "/api/tasks",
            files={"file": ("uszkodzony_kontener.mp4", fh, "video/mp4")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    assert bad_ingress.status_code == 400
    assert bad_ingress.json().get("detail")

    # 2. Submit two tasks side-by-side: task A (mid-stream decode corruption in worker) + task B (valid)
    with open(sample_suite.valid_mp4_720p, "rb") as fh_a:
        res_a = client.post(
            "/api/tasks",
            files={"file": ("uszkodzony_strumien.mp4", fh_a, "video/mp4")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    with open(sample_suite.valid_mov_720p, "rb") as fh_b:
        res_b = client.post(
            "/api/tasks",
            files={"file": ("poprawny_wywiad.mov", fh_b, "video/quicktime")},
            data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
        )
    assert res_a.status_code == 201 and res_b.status_code == 201
    bad_task_id = res_a.json()["id"]
    good_task_id = res_b.json()["id"]

    # Task A fails inside isolated worker -> mark_failed sets status='failed' & wipes processing key
    mark_failed(bad_task_id, "Błąd dekodowania strumienia wideo: uszkodzone ramki H.264.")

    # Sibling Task B completes normally -> review -> approve -> download
    _simulate_workers_finished_preview(
        backend_harness, good_task_id, sample_suite.valid_mov_720p.read_bytes()
    )
    assert client.post(f"/api/tasks/{good_task_id}/approve").status_code == 202

    bad_state = client.get(f"/api/tasks/{bad_task_id}").json()
    good_state = client.get(f"/api/tasks/{good_task_id}").json()
    assert bad_state["status"] == "failed"
    assert "uszkodzone" in (bad_state["error_message"] or "").lower()
    assert good_state["status"] == "approved"
    assert client.get(f"/api/tasks/{good_task_id}/result").status_code == 200
    assert client.get("/api/health").status_code == 200


# ---------------------------------------------------------------------------
# Audit immutability, RBAC matrix, session expiry, Reporter RODO Art. 9, Stats + CSV
# ---------------------------------------------------------------------------


@pytest.mark.backend
@pytest.mark.security
def test_audit_log_is_strictly_immutable_at_api_and_db_trigger_level(
    backend_harness: BackendTestHarness,
) -> None:
    """WF-27: Wpisów w dzienniku audytu nie można modyfikować ani usuwać (API + triggery DB)."""
    _login_as(backend_harness, "admin")
    client = backend_harness.client

    audit_list = client.get("/api/audit")
    assert audit_list.status_code == 200
    items = audit_list.json()["items"]
    assert len(items) >= 1
    first_id = items[0]["id"]

    # Read-only HTTP contract: no mutation verbs permitted on /api/audit
    for method in ("put", "patch", "delete", "post"):
        r = getattr(client, method)("/api/audit")
        assert r.status_code == 405
        r_item = getattr(client, method)(f"/api/audit/{first_id}")
        assert r_item.status_code in (404, 405)

    # Direct SQL UPDATE and DELETE on `audit_events` must be blocked by DB triggers
    with pytest.raises(DatabaseError):
        with backend_harness.engine.begin() as conn:
            conn.exec_driver_sql("UPDATE audit_events SET ip = '198.51.100.99'")

    with pytest.raises(DatabaseError):
        with backend_harness.engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM audit_events")

    # Verify PostgreSQL migration & contract schema also contain `prevent_audit_modification()`
    schema_sql = (REPO_ROOT / "docs" / "contracts" / "schema.sql").read_text(encoding="utf-8")
    migration_py = (
        REPO_ROOT / "backend" / "alembic" / "versions" / "0001_initial_schema.py"
    ).read_text(encoding="utf-8")
    for source_text in (schema_sql, migration_py):
        assert "prevent_audit_modification" in source_text
        assert "trg_audit_no_update" in source_text
        assert "trg_audit_no_delete" in source_text


@pytest.mark.backend
@pytest.mark.security
def test_rbac_matrix_and_session_idle_expiration(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """WF-03, WF-04 (PDF 6.1): Rygorystyczna macierz uprawnień 3 ról oraz wygasanie sesji po 30 min."""
    client = backend_harness.client

    # 1. Editor permissions & restrictions
    _login_as(backend_harness, "editor")
    assert client.get("/api/tasks").status_code == 200
    assert client.get("/api/reporters").status_code == 200
    assert client.get("/api/stats/global").status_code == 200
    assert client.get("/api/users").status_code == 403
    assert client.put("/api/settings/retention", json={"default_retention_s": 3600}).status_code == 403
    assert client.get("/api/audit").status_code == 403
    assert client.get("/api/restore/tasks").status_code == 403

    # 2. Restorer permissions & restrictions
    _login_as(backend_harness, "restorer")
    assert client.get("/api/restore/tasks").status_code == 200
    assert client.get("/api/audit").status_code == 200
    assert client.get("/api/tasks").status_code == 403
    assert client.get("/api/users").status_code == 403
    assert client.get("/api/stats/global").status_code == 403
    assert client.get("/api/reporters").status_code == 403

    # 3. Admin permissions & restrictions
    _login_as(backend_harness, "admin")
    assert client.get("/api/users").status_code == 200
    assert client.get("/api/audit").status_code == 200
    assert client.get("/api/stats/global").status_code == 200
    assert client.put("/api/settings/retention", json={"default_retention_s": 7200}).status_code == 200
    assert client.get("/api/tasks").status_code == 403
    assert client.get("/api/restore/tasks").status_code == 403
    with open(sample_suite.valid_mp4_720p, "rb") as fh:
        assert (
            client.post(
                "/api/tasks",
                files={"file": ("admin_upload.mp4", fh, "video/mp4")},
                data={"scope_face": "true", "scope_txt": "true", "scope_voice": "true"},
            ).status_code
            == 403
        )

    # 4. WF-04: Session idle timeout after 30 minutes (1800 s) of inactivity
    with backend_harness.session_factory() as db:
        for sess in db.scalars(select(UserSession)).all():
            sess.last_activity_at = int(time.time()) - 1805
            sess.expires_at = int(time.time()) - 5
        db.commit()

    assert client.get("/api/auth/me").status_code == 401


@pytest.mark.backend
def test_reporter_profile_rodo_consent_and_statistics_csv_export(
    backend_harness: BackendTestHarness,
    sample_suite: SampleSuite,
) -> None:
    """WF-05, NF-20, WF-30, WF-31: Tworzenie profilu reportera (zgoda RODO art. 9, >=30 s audio,
    3-10 zdjęć) oraz statystyki pojedynczego pliku i globalne z eksportem CSV UTF-8 BOM."""
    client = backend_harness.client
    _login_as(backend_harness, "admin")

    # Reject voice sample < 30 s (12 s)
    photo_handles = [open(p, "rb") for p in sample_suite.reporter_photos]
    try:
        with open(sample_suite.invalid_short_voice_wav, "rb") as short_v:
            res_short = client.post(
                "/api/reporters",
                data={"name": "Karol Reporter", "consent_at": str(int(time.time()) - 60)},
                files=[
                    *[("photos", (p.name, fh, "image/png")) for p, fh in zip(sample_suite.reporter_photos, photo_handles)],
                    ("voice_sample", ("short.wav", short_v, "audio/wav")),
                ],
            )
        assert res_short.status_code == 422
    finally:
        for fh in photo_handles:
            fh.close()

    # Valid reporter profile (3 single-face photos + 35 s voice + RODO Art. 9 consent timestamp)
    photo_handles = [open(p, "rb") for p in sample_suite.reporter_photos]
    try:
        with open(sample_suite.reporter_voice_wav, "rb") as ok_v:
            res_rep = client.post(
                "/api/reporters",
                data={"name": "Anna Kowalska", "consent_at": "1764000000"},
                files=[
                    *[("photos", (p.name, fh, "image/png")) for p, fh in zip(sample_suite.reporter_photos, photo_handles)],
                    ("voice_sample", ("reporter_35s.wav", ok_v, "audio/wav")),
                ],
            )
        assert res_rep.status_code == 201, res_rep.text
        rep_body = res_rep.json()
        assert rep_body["photo_count"] == 3
        assert rep_body["voice_duration_s"] >= 30.0
        assert rep_body["consent_at"] == 1764000000
    finally:
        for fh in photo_handles:
            fh.close()

    # Create & finalize a task as editor, then verify single-task stats, global stats & CSV UTF-8 BOM
    _login_as(backend_harness, "editor")
    with open(sample_suite.valid_mp4_720p, "rb") as fh:
        up = client.post(
            "/api/tasks",
            files={"file": ("statystyki_test.mp4", fh, "video/mp4")},
            data={
                "scope_face": "true",
                "scope_txt": "true",
                "scope_voice": "true",
                "reporter_id": rep_body["id"],
            },
        )
    assert up.status_code == 201
    task_id = up.json()["id"]
    _simulate_workers_finished_preview(
        backend_harness,
        task_id,
        sample_suite.valid_mp4_720p.read_bytes(),
        faces=4,
        plates=2,
        texts=3,
        words_removed=7,
        frames=50,
        fps=25.0,
    )

    single_stats = client.get(f"/api/stats/tasks/{task_id}")
    assert single_stats.status_code == 200
    st = single_stats.json()
    assert st["faces"] == 4
    assert st["plates"] == 2
    assert st["texts"] == 3
    assert st["words_removed"] == 7
    assert st["frames"] == 50
    assert st["fps"] == pytest.approx(25.0)
    assert st["bytes_in"] > 0

    global_stats = client.get("/api/stats/global")
    assert global_stats.status_code == 200
    gs = global_stats.json()
    assert gs["tasks_count"] >= 1
    assert gs["total_faces"] >= 4
    assert gs["total_words_removed"] >= 7

    csv_res = client.get("/api/stats/global/export.csv")
    assert csv_res.status_code == 200
    assert csv_res.headers["content-type"].startswith("text/csv")
    # UTF-8 BOM required for Excel compatibility in Polish locales (WF-31)
    assert csv_res.content.startswith(b"\xef\xbb\xbf")
    decoded_csv = csv_res.content.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(decoded_csv)))
    assert rows[0][0] == "ID zadania"
    assert any(r[0] == task_id for r in rows[1:])
    assert rows[-1][0] == "PODSUMOWANIE"
