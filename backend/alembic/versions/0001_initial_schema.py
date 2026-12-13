"""Initial ReportersWatch schema (all 10 tables + immutable audit trigger).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-13
"""

from __future__ import annotations

from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('CREATE EXTENSION IF NOT EXISTS "pgcrypto";')

    # 8 PostgreSQL enum types matching docs/contracts/schema.sql
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE user_role AS ENUM ('editor', 'restorer', 'admin');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE task_type AS ENUM ('file', 'live');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE task_status AS ENUM ('queued', 'processing', 'review', 'rendering', 'approved', 'failed');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE track_category AS ENUM ('face', 'plate', 'text');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE track_source AS ENUM ('auto', 'manual');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE pii_type AS ENUM (
                'person_name', 'pesel', 'address', 'phone', 'email',
                'document_number', 'bank_account', 'license_plate', 'birth_date'
            );
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE speech_action AS ENUM ('keep', 'beep');
        EXCEPTION WHEN duplicate_object THEN NULL; END $$;
        """
    )
    op.execute(
        """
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
        """
    )

    # 1. users
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            login           VARCHAR(128) NOT NULL UNIQUE,
            password_hash   TEXT NOT NULL,
            totp_secret     BYTEA NOT NULL,
            role            user_role NOT NULL,
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until    BIGINT NULL,
            created_at      BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT
        );
        """
    )

    # 2. sessions
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id          UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            token_hash       VARCHAR(64) NOT NULL UNIQUE,
            ip               VARCHAR(64) NOT NULL,
            created_at       BIGINT NOT NULL,
            last_activity_at BIGINT NOT NULL,
            expires_at       BIGINT NOT NULL
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);")

    # 3. system_settings
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS system_settings (
            id                  INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),
            default_retention_s INTEGER NOT NULL DEFAULT 86400 CHECK (default_retention_s BETWEEN 5 AND 604800),
            updated_at          BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT,
            updated_by          UUID NULL REFERENCES users(id) ON DELETE SET NULL
        );
        """
    )

    # 4. reporter_profiles
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS reporter_profiles (
            id                        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            name                      VARCHAR(255) NOT NULL,
            face_embeddings_encrypted BYTEA NOT NULL,
            voice_embedding_encrypted BYTEA NOT NULL,
            photo_count               INTEGER NOT NULL CHECK (photo_count BETWEEN 3 AND 10),
            voice_duration_s          DOUBLE PRECISION NOT NULL CHECK (voice_duration_s >= 30.0),
            consent_at                BIGINT NOT NULL,
            created_by                UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
            created_at                BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT
        );
        """
    )

    # 5. tasks
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id                     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            owner_id               UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            type                   task_type NOT NULL,
            original_filename      VARCHAR(512) NULL,
            media_format           VARCHAR(16) NULL,
            video_codec            VARCHAR(32) NULL,
            width                  INTEGER NULL,
            height                 INTEGER NULL,
            fps                    DOUBLE PRECISION NULL,
            scope_face             BOOLEAN NOT NULL DEFAULT TRUE,
            scope_txt              BOOLEAN NOT NULL DEFAULT TRUE,
            scope_voice            BOOLEAN NOT NULL DEFAULT TRUE,
            reporter_id            UUID NULL REFERENCES reporter_profiles(id) ON DELETE SET NULL,
            status                 task_status NOT NULL DEFAULT 'queued',
            progress_pct           INTEGER NOT NULL DEFAULT 0 CHECK (progress_pct BETWEEN 0 AND 100),
            error_message          TEXT NULL,
            rtsp_source_url        TEXT NULL,
            rtsp_output_url        TEXT NULL,
            retention_s            INTEGER NOT NULL CHECK (retention_s BETWEEN 5 AND 604800),
            processing_wrapped_key BYTEA NULL,
            original_deleted       BOOLEAN NOT NULL DEFAULT FALSE,
            created_at             BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT,
            finished_at            BIGINT NULL,
            CHECK (scope_face OR scope_txt OR scope_voice)
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_tasks_owner_id ON tasks(owner_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);")

    # 6. encrypted_originals
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS encrypted_originals (
            task_id     UUID PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
            path        TEXT NOT NULL,
            nonce       BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
            wrapped_key BYTEA NOT NULL,
            kdf_salt    BYTEA NOT NULL CHECK (octet_length(kdf_salt) = 16),
            sha256      VARCHAR(64) NOT NULL,
            delete_at   BIGINT NULL
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_encrypted_originals_delete_at ON encrypted_originals(delete_at);"
    )

    # 7. tracks
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS tracks (
            id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            task_id     UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
            category    track_category NOT NULL,
            pseudonym   VARCHAR(64) NOT NULL,
            is_reporter BOOLEAN NOT NULL DEFAULT FALSE,
            boxes       JSONB NOT NULL DEFAULT '[]'::jsonb,
            source      track_source NOT NULL DEFAULT 'auto',
            enabled     BOOLEAN NOT NULL DEFAULT TRUE
        );
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_tracks_task_id ON tracks(task_id);")

    # 8. speech_segments
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS speech_segments (
            id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            task_id        UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
            speaker        VARCHAR(64) NOT NULL,
            start_ms       INTEGER NOT NULL CHECK (start_ms >= 0),
            end_ms         INTEGER NOT NULL CHECK (end_ms >= start_ms),
            text_encrypted BYTEA NOT NULL,
            pii_type       pii_type NULL,
            action         speech_action NOT NULL DEFAULT 'keep',
            source         track_source NOT NULL DEFAULT 'auto',
            is_reporter    BOOLEAN NOT NULL DEFAULT FALSE
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_speech_segments_task_id ON speech_segments(task_id);"
    )

    # 9. audit_events (IMMUTABLE - no ON DELETE SET NULL so DELETE on users/tasks never triggers UPDATE on audit_events)
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_events (
            id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id   UUID NULL,
            action    audit_action NOT NULL,
            task_id   UUID NULL,
            timestamp BIGINT NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())::BIGINT,
            ip        VARCHAR(64) NOT NULL,
            details   JSONB NULL
        );
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_events_timestamp ON audit_events(timestamp DESC);"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_events_task_id ON audit_events(task_id);")

    # Immutability trigger blocking UPDATE and DELETE on audit_events (WF-27)
    op.execute(
        """
        CREATE OR REPLACE FUNCTION prevent_audit_modification()
        RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION 'Dziennik audytu jest niezmienny (operacja % zabroniona)', TG_OP;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute("DROP TRIGGER IF EXISTS trg_audit_no_update ON audit_events;")
    op.execute(
        """
        CREATE TRIGGER trg_audit_no_update
            BEFORE UPDATE ON audit_events
            FOR EACH ROW EXECUTE FUNCTION prevent_audit_modification();
        """
    )
    op.execute("DROP TRIGGER IF EXISTS trg_audit_no_delete ON audit_events;")
    op.execute(
        """
        CREATE TRIGGER trg_audit_no_delete
            BEFORE DELETE ON audit_events
            FOR EACH ROW EXECUTE FUNCTION prevent_audit_modification();
        """
    )

    # 10. task_stats
    op.execute(
        """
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
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_audit_no_delete ON audit_events;")
    op.execute("DROP TRIGGER IF EXISTS trg_audit_no_update ON audit_events;")
    op.execute("DROP FUNCTION IF EXISTS prevent_audit_modification();")

    for table in (
        "task_stats",
        "audit_events",
        "speech_segments",
        "tracks",
        "encrypted_originals",
        "tasks",
        "reporter_profiles",
        "system_settings",
        "sessions",
        "users",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")

    for enum_name in (
        "audit_action",
        "speech_action",
        "pii_type",
        "track_source",
        "track_category",
        "task_status",
        "task_type",
        "user_role",
    ):
        op.execute(f"DROP TYPE IF EXISTS {enum_name} CASCADE;")
