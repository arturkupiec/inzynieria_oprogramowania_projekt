-- ReportersWatch PostgreSQL 16 Schema (Contract - Phase 0)
-- Conformant with Section 7.4 of Projekt2_Anonimizacja_ReportersWatch.pdf

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Enums
DO $$ BEGIN
    CREATE TYPE user_role AS ENUM ('editor', 'restorer', 'admin');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE task_type AS ENUM ('file', 'live');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE task_status AS ENUM ('queued', 'processing', 'review', 'rendering', 'approved', 'failed');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE track_category AS ENUM ('face', 'plate', 'text');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE track_source AS ENUM ('auto', 'manual');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE pii_type AS ENUM (
        'person_name', 'pesel', 'address', 'phone', 'email',
        'document_number', 'bank_account', 'license_plate', 'birth_date'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE speech_action AS ENUM ('keep', 'beep');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE audit_action AS ENUM (
        'login_success', 'login_failed', 'account_locked', 'logout',
        'user_created', 'user_updated', 'user_deleted',
        'reporter_created', 'reporter_deleted',
        'task_created', 'task_corrections_saved', 'task_approved', 'task_deleted',
        'live_started', 'live_stopped', 'live_failsafe_triggered',
        'original_restored', 'original_restore_denied',
        'retention_config_changed', 'retention_purged'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

-- 1. User
CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    login           VARCHAR(128) NOT NULL UNIQUE,
    password_hash   TEXT NOT NULL,                          -- Argon2id hash
    totp_secret     BYTEA NOT NULL,                         -- AES-256-GCM encrypted using SERVER_MASTER_KEY
    role            user_role NOT NULL,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until    BIGINT NULL,                            -- Unix epoch seconds
    created_at      BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT
);

-- Helper: Sessions (sliding 30 min idle expiration)
CREATE TABLE IF NOT EXISTS sessions (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash       VARCHAR(64) NOT NULL UNIQUE,           -- SHA-256 hex of session cookie token
    ip               VARCHAR(64) NOT NULL,
    created_at       BIGINT NOT NULL,
    last_activity_at BIGINT NOT NULL,
    expires_at       BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);

-- Helper: System Settings (default retention 5..604800, default 86400s = 24h)
CREATE TABLE IF NOT EXISTS system_settings (
    id                  INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    default_retention_s INTEGER NOT NULL DEFAULT 86400 CHECK (default_retention_s BETWEEN 5 AND 604800),
    updated_at          BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT,
    updated_by          UUID NULL REFERENCES users(id) ON DELETE SET NULL
);

-- 2. ReporterProfile (RODO Art. 9 consent + encrypted biometric embeddings)
CREATE TABLE IF NOT EXISTS reporter_profiles (
    id                        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name                      VARCHAR(255) NOT NULL,
    face_embeddings_encrypted BYTEA NOT NULL,               -- AES-256-GCM encrypted JSON/msgpack of float[3..10][512]
    voice_embedding_encrypted BYTEA NOT NULL,               -- AES-256-GCM encrypted float[192]
    photo_count               INTEGER NOT NULL CHECK (photo_count BETWEEN 3 AND 10),
    voice_duration_s          DOUBLE PRECISION NOT NULL CHECK (voice_duration_s >= 30.0),
    consent_at                BIGINT NOT NULL,              -- Unix epoch seconds (RODO Art. 9)
    created_by                UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    created_at                BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT
);

-- 3. Task
CREATE TABLE IF NOT EXISTS tasks (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id              UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    type                  task_type NOT NULL,
    original_filename     VARCHAR(512) NULL,
    media_format          VARCHAR(16) NULL,                 -- mp4, mov, mp3, rtsp
    video_codec           VARCHAR(32) NULL,                 -- h264, hevc, null
    width                 INTEGER NULL,
    height                INTEGER NULL,
    fps                   DOUBLE PRECISION NULL,
    scope_face            BOOLEAN NOT NULL DEFAULT TRUE,
    scope_txt             BOOLEAN NOT NULL DEFAULT TRUE,
    scope_voice           BOOLEAN NOT NULL DEFAULT TRUE,
    reporter_id           UUID NULL REFERENCES reporter_profiles(id) ON DELETE SET NULL,
    status                task_status NOT NULL DEFAULT 'queued',
    progress_pct          INTEGER NOT NULL DEFAULT 0 CHECK (progress_pct BETWEEN 0 AND 100),
    error_message         TEXT NULL,
    rtsp_source_url       TEXT NULL,
    rtsp_output_url       TEXT NULL,
    retention_s           INTEGER NOT NULL CHECK (retention_s BETWEEN 5 AND 604800),
    processing_wrapped_key BYTEA NULL,                      -- Ephemeral SERVER_MASTER_KEY-wrapped DEK only until approved/failed; wiped to NULL after
    original_deleted      BOOLEAN NOT NULL DEFAULT FALSE,   -- True after crypto-shredding ("Oryginał usunięty")
    created_at            BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT,
    finished_at           BIGINT NULL,                      -- Unix epoch when approved (files) or stopped (live)
    CHECK (scope_face OR scope_txt OR scope_voice)
);
CREATE INDEX IF NOT EXISTS idx_tasks_owner_id ON tasks(owner_id);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

-- 4. EncryptedOriginal
CREATE TABLE IF NOT EXISTS encrypted_originals (
    task_id     UUID PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    nonce       BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
    wrapped_key BYTEA NOT NULL,                             -- DEK wrapped with Argon2id(RESTORER_KEY_PASSWORD, kdf_salt)
    kdf_salt    BYTEA NOT NULL CHECK (octet_length(kdf_salt) = 16),
    sha256      VARCHAR(64) NOT NULL,                       -- SHA-256 hex of plaintext original
    delete_at   BIGINT NULL                                 -- finished_at + retention_s (set upon approval/live end)
);
CREATE INDEX IF NOT EXISTS idx_encrypted_originals_delete_at ON encrypted_originals(delete_at);

-- 5. Track (visual object tracks: face, plate, text)
CREATE TABLE IF NOT EXISTS tracks (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id     UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    category    track_category NOT NULL,
    pseudonym   VARCHAR(64) NOT NULL,                       -- e.g. "Osoba 1", "Tablica 1", "Tekst 1", or "Reporter"
    is_reporter BOOLEAN NOT NULL DEFAULT FALSE,
    boxes       JSONB NOT NULL DEFAULT '[]'::jsonb,         -- [[frame, x, y, w, h], ...]
    source      track_source NOT NULL DEFAULT 'auto',
    enabled     BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX IF NOT EXISTS idx_tracks_task_id ON tracks(task_id);

-- 6. SpeechSegment (ASR + PII + speaker diarization)
CREATE TABLE IF NOT EXISTS speech_segments (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id        UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    speaker        VARCHAR(64) NOT NULL,                    -- "Reporter", "Osoba 1", "Osoba 2", ...
    start_ms       INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms         INTEGER NOT NULL CHECK (end_ms >= start_ms),
    text_encrypted BYTEA NOT NULL,                          -- AES-256-GCM encrypted UTF-8 transcript text
    pii_type       pii_type NULL,
    action         speech_action NOT NULL DEFAULT 'keep',
    source         track_source NOT NULL DEFAULT 'auto',
    is_reporter    BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_speech_segments_task_id ON speech_segments(task_id);

-- 7. AuditEvent (IMMUTABLE)
CREATE TABLE IF NOT EXISTS audit_events (
    id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id   UUID NULL REFERENCES users(id) ON DELETE SET NULL,
    action    audit_action NOT NULL,
    task_id   UUID NULL REFERENCES tasks(id) ON DELETE SET NULL,
    timestamp BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT,
    ip        VARCHAR(64) NOT NULL,
    details   JSONB NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_events_timestamp ON audit_events(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_events_task_id ON audit_events(task_id);

-- Immutability trigger for audit_events (WF-27)
CREATE OR REPLACE FUNCTION prevent_audit_modification()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'Dziennik audytu jest niezmienny (operacja % zabroniona)', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_audit_no_update ON audit_events;
CREATE TRIGGER trg_audit_no_update
    BEFORE UPDATE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION prevent_audit_modification();

DROP TRIGGER IF EXISTS trg_audit_no_delete ON audit_events;
CREATE TRIGGER trg_audit_no_delete
    BEFORE DELETE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION prevent_audit_modification();

-- 8. TaskStats
CREATE TABLE IF NOT EXISTS task_stats (
    task_id       UUID PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    faces         INTEGER NOT NULL DEFAULT 0,
    plates        INTEGER NOT NULL DEFAULT 0,
    texts         INTEGER NOT NULL DEFAULT 0,
    words_removed INTEGER NOT NULL DEFAULT 0,
    frames        INTEGER NOT NULL DEFAULT 0,
    fps           DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rtf           DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    bytes_in      BIGINT NOT NULL DEFAULT 0,
    duration_s    INTEGER NOT NULL DEFAULT 0
);
