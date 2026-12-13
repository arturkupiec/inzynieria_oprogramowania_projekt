"""Tests for reporter biometric profile creation and validation (WF-05, NF-20)."""

from __future__ import annotations

import time
import uuid

from app.models import ReporterProfile
from app.security import decrypt_json_field
from shared.config import get_settings
from tests.conftest import ADMIN_CREDS, EDITOR_CREDS, login_as, make_png, make_valid_wav


def test_reporter_profile_validation_and_encrypted_embeddings(client, db_session, env_setup):
    login_as(client, ADMIN_CREDS)
    good_photo = make_png(64, 64, uniform=False)
    blank_photo = make_png(64, 64, uniform=True)
    wav_35s = make_valid_wav(duration_s=35.0)
    wav_10s = make_valid_wav(duration_s=10.0)
    consent = int(time.time())

    # Too few photos (2 < 3) -> 422
    r_few = client.post(
        "/api/reporters",
        data={"name": "Anna Nowak", "consent_at": str(consent)},
        files=[
            ("photos", ("p1.png", good_photo, "image/png")),
            ("photos", ("p2.png", good_photo, "image/png")),
            ("voice_sample", ("voice.wav", wav_35s, "audio/wav")),
        ],
    )
    assert r_few.status_code == 422

    # Voice sample < 30s -> 422
    r_short_voice = client.post(
        "/api/reporters",
        data={"name": "Anna Nowak", "consent_at": str(consent)},
        files=[
            ("photos", ("p1.png", good_photo, "image/png")),
            ("photos", ("p2.png", good_photo, "image/png")),
            ("photos", ("p3.png", good_photo, "image/png")),
            ("voice_sample", ("short.wav", wav_10s, "audio/wav")),
        ],
    )
    assert r_short_voice.status_code == 422
    assert "30 sekund" in r_short_voice.json()["detail"].lower()

    # Photo with no face (blank uniform image) -> 422
    r_no_face = client.post(
        "/api/reporters",
        data={"name": "Anna Nowak", "consent_at": str(consent)},
        files=[
            ("photos", ("p1.png", good_photo, "image/png")),
            ("photos", ("blank.png", blank_photo, "image/png")),
            ("photos", ("p3.png", good_photo, "image/png")),
            ("voice_sample", ("voice.wav", wav_35s, "audio/wav")),
        ],
    )
    assert r_no_face.status_code == 422
    assert "twarzy" in r_no_face.json()["detail"].lower()

    # Valid profile (3 photos + 35s voice + RODO consent_at) -> 201
    r_ok = client.post(
        "/api/reporters",
        data={"name": "Anna Nowak", "consent_at": str(consent)},
        files=[
            ("photos", ("p1.png", good_photo, "image/png")),
            ("photos", ("p2.png", good_photo, "image/png")),
            ("photos", ("p3.png", good_photo, "image/png")),
            ("voice_sample", ("voice.wav", wav_35s, "audio/wav")),
        ],
    )
    assert r_ok.status_code == 201, r_ok.text
    rid = r_ok.json()["id"]
    assert r_ok.json()["photo_count"] == 3
    assert r_ok.json()["voice_duration_s"] >= 30.0
    assert r_ok.json()["consent_at"] == consent

    # Embeddings are stored encrypted in DB and decrypt to [3][512] and [192]
    profile = db_session.get(ReporterProfile, uuid.UUID(rid))
    assert profile is not None
    settings = get_settings()
    face_embs = decrypt_json_field(profile.face_embeddings_encrypted, settings.server_master_key)
    voice_emb = decrypt_json_field(profile.voice_embedding_encrypted, settings.server_master_key)
    assert len(face_embs) == 3 and all(len(e) == 512 for e in face_embs)
    assert len(voice_emb) == 192

    # Ephemeral work dir was cleaned up
    assert list((env_setup["storage_dir"] / "work").glob("*")) == []

    # Editor can list reporters but cannot delete
    client.post("/api/auth/logout")
    login_as(client, EDITOR_CREDS)
    assert len(client.get("/api/reporters").json()) == 1
    assert client.delete(f"/api/reporters/{rid}").status_code == 403

    # Admin deletes reporter
    client.post("/api/auth/logout")
    login_as(client, ADMIN_CREDS)
    assert client.delete(f"/api/reporters/{rid}").status_code == 204
