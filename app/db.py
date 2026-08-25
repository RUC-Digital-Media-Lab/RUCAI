from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Optional

import psycopg
from pgvector.psycopg import register_vector

from .config import Settings


VALID_JOB_STATUSES = {"queued", "running", "done", "failed"}


def get_connection(settings: Settings) -> psycopg.Connection:
    conn = psycopg.connect(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name,
        user=settings.db_user,
        password=settings.db_password,
        autocommit=False,
    )
    register_vector(conn)
    return conn


def ensure_schema(settings: Settings) -> None:
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS courses (
                    id BIGSERIAL PRIMARY KEY,
                    owner_username TEXT,
                    title TEXT NOT NULL,
                    description TEXT,
                    is_active BOOLEAN NOT NULL DEFAULT FALSE,
                    is_locked BOOLEAN NOT NULL DEFAULT FALSE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'courses'
                      AND column_name = 'owner_username'
                );
                """
            )
            has_owner_username = cur.fetchone()[0]
            if not has_owner_username:
                cur.execute("ALTER TABLE courses ADD COLUMN owner_username TEXT;")
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'courses'
                      AND column_name = 'is_locked'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE courses ADD COLUMN is_locked BOOLEAN NOT NULL DEFAULT FALSE;")
            cur.execute(
                """
                UPDATE courses
                SET owner_username = %s
                WHERE owner_username IS NULL OR owner_username = '';
                """,
                (settings.auth_username,),
            )
            cur.execute("ALTER TABLE courses ALTER COLUMN owner_username SET NOT NULL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS course_prompts (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL UNIQUE REFERENCES courses(id) ON DELETE CASCADE,
                    editable_instructions TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute("DROP INDEX IF EXISTS idx_courses_single_active;")
            cur.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_courses_active_by_owner
                ON courses (owner_username)
                WHERE is_active = TRUE;
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT REFERENCES courses(id) ON DELETE CASCADE,
                    path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    language TEXT,
                    source TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'documents'
                      AND column_name = 'course_id'
                );
                """
            )
            has_course_id = cur.fetchone()[0]
            if not has_course_id:
                cur.execute("ALTER TABLE documents ADD COLUMN course_id BIGINT;")
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'documents'
                      AND column_name = 'language'
                );
                """
            )
            has_language = cur.fetchone()[0]
            if not has_language:
                cur.execute("ALTER TABLE documents ADD COLUMN language TEXT;")
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'documents'
                      AND column_name = 'display_name'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE documents ADD COLUMN display_name TEXT;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id BIGSERIAL PRIMARY KEY,
                    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_start INTEGER,
                    page_end INTEGER,
                    section_title TEXT,
                    chunk_role TEXT NOT NULL DEFAULT 'content',
                    content TEXT NOT NULL,
                    embedding vector,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'chunks'
                      AND column_name = 'chunk_role'
                );
                """
            )
            has_chunk_role = cur.fetchone()[0]
            if not has_chunk_role:
                cur.execute("ALTER TABLE chunks ADD COLUMN chunk_role TEXT DEFAULT 'content';")
            cur.execute("UPDATE chunks SET chunk_role = 'content' WHERE chunk_role IS NULL OR chunk_role = '';")
            cur.execute("ALTER TABLE chunks ALTER COLUMN chunk_role SET NOT NULL;")
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                ON chunks(document_id);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_document_role
                ON chunks(document_id, chunk_role);
                """
            )
            # Backfill likely bibliography/reference chunks on existing data.
            cur.execute(
                """
                UPDATE chunks
                SET chunk_role = 'reference'
                WHERE chunk_role <> 'reference'
                  AND (
                    content ~* '(references|bibliography|acknowledgements|declaration of conflicting interests|litteratur|referencer|kildeliste|works cited)'
                    OR content ~* '\\mdoi[:[:space:]]'
                    OR content ~* '\\([12][0-9]{3}\\).+\\([12][0-9]{3}\\)'
                  );
                """
            )
            # Revert over-classification from older heuristics.
            cur.execute(
                """
                UPDATE chunks
                SET chunk_role = 'content'
                WHERE chunk_role = 'reference'
                  AND NOT (
                    content ~* '(references|bibliography|acknowledgements|declaration of conflicting interests|litteratur|referencer|kildeliste|works cited)'
                    OR content ~* '\\mdoi[:[:space:]]'
                    OR content ~* '\\([12][0-9]{3}\\).+\\([12][0-9]{3}\\)'
                    OR content ~ ';.*;.*;'
                  );
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    document_id BIGINT REFERENCES documents(id) ON DELETE SET NULL,
                    path TEXT NOT NULL,
                    scan_mode TEXT NOT NULL DEFAULT 'digital',
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_course_id
                ON chat_messages(course_id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS usage_events (
                    id BIGSERIAL PRIMARY KEY,
                    username TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
                    duration_seconds DOUBLE PRECISION NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_usage_events_user_time
                ON usage_events(username, created_at);
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'usage_events' AND column_name = 'duration_seconds'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute(
                    "ALTER TABLE usage_events ADD COLUMN duration_seconds DOUBLE PRECISION NOT NULL DEFAULT 0;"
                )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_conversations (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'chat_messages' AND column_name = 'conversation_id'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute(
                    """
                    ALTER TABLE chat_messages ADD COLUMN conversation_id BIGINT
                    REFERENCES chat_conversations(id) ON DELETE CASCADE;
                    """
                )
            # Existing courses have one unnamed thread each. Give it a home so
            # the archive is populated rather than starting empty on upgrade.
            cur.execute(
                """
                INSERT INTO chat_conversations (course_id, title)
                SELECT DISTINCT course_id, 'Tidligere chat'
                FROM chat_messages
                WHERE conversation_id IS NULL;
                """
            )
            cur.execute(
                """
                UPDATE chat_messages m
                SET conversation_id = c.id
                FROM chat_conversations c
                WHERE m.conversation_id IS NULL
                  AND c.course_id = m.course_id
                  AND c.title = 'Tidligere chat';
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
                ON chat_messages(conversation_id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sparring_conversations (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sparring_messages (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id BIGINT NOT NULL
                        REFERENCES sparring_conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sparring_messages_conversation
                ON sparring_messages(conversation_id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS exercises (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    exercise_type TEXT NOT NULL,
                    params JSONB,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'courses' AND column_name = 'is_library'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE courses ADD COLUMN is_library BOOLEAN NOT NULL DEFAULT FALSE;")
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'courses' AND column_name = 'workspace_type'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute(
                    "ALTER TABLE courses ADD COLUMN workspace_type TEXT NOT NULL DEFAULT 'teaching';"
                )
            for column, ddl in (
                ("term_year", "ALTER TABLE courses ADD COLUMN term_year INTEGER;"),
                ("term_season", "ALTER TABLE courses ADD COLUMN term_season TEXT;"),
            ):
                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name = 'courses' AND column_name = %s
                    );
                    """,
                    (column,),
                )
                if not cur.fetchone()[0]:
                    cur.execute(ddl)
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'bot_instances' AND column_name = 'library_course_id'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute(
                    "ALTER TABLE bot_instances ADD COLUMN library_course_id BIGINT "
                    "REFERENCES courses(id) ON DELETE SET NULL;"
                )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS course_blocks (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    goal TEXT,
                    position INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_course_blocks_course
                ON course_blocks(course_id, position);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS block_documents (
                    block_id BIGINT NOT NULL REFERENCES course_blocks(id) ON DELETE CASCADE,
                    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    PRIMARY KEY (block_id, document_id)
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'documents' AND column_name = 'applies_to_all_blocks'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute(
                    "ALTER TABLE documents ADD COLUMN applies_to_all_blocks BOOLEAN NOT NULL DEFAULT FALSE;"
                )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'bot_instances' AND column_name = 'source_block_id'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE bot_instances ADD COLUMN source_block_id BIGINT;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_settings (
                    id INTEGER PRIMARY KEY DEFAULT 1,
                    provider TEXT NOT NULL DEFAULT 'ollama',
                    chat_model TEXT,
                    api_key_encrypted TEXT,
                    api_key_hint TEXT,
                    updated_by TEXT,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    CONSTRAINT llm_settings_single_row CHECK (id = 1)
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_exercises_course_id
                ON exercises(course_id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_instances (
                    id BIGSERIAL PRIMARY KEY,
                    owner_username TEXT NOT NULL,
                    source_course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    instance_code TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    editable_instructions_snapshot TEXT NOT NULL,
                    locked_safety_block_snapshot TEXT NOT NULL,
                    effective_system_prompt_snapshot TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    published_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'bot_instances'
                      AND column_name = 'instance_password_plain'
                );
                """
            )
            has_instance_password_plain = cur.fetchone()[0]
            if has_instance_password_plain:
                cur.execute(
                    """
                    UPDATE bot_instances
                    SET instance_password_plain = NULL
                    WHERE instance_password_plain IS NOT NULL;
                    """
                )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_bot_instances_owner
                ON bot_instances(owner_username);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS student_chat_messages (
                    id BIGSERIAL PRIMARY KEY,
                    instance_id BIGINT NOT NULL REFERENCES bot_instances(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_student_chat_messages_instance_id
                ON student_chat_messages(instance_id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS student_chat_conversations (
                    id BIGSERIAL PRIMARY KEY,
                    instance_id BIGINT NOT NULL REFERENCES bot_instances(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'student_chat_messages' AND column_name = 'conversation_id'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute(
                    """
                    ALTER TABLE student_chat_messages ADD COLUMN conversation_id BIGINT
                    REFERENCES student_chat_conversations(id) ON DELETE CASCADE;
                    """
                )
            # Same treatment the teacher chat got: existing threads are filed
            # rather than stranded when conversations arrive.
            cur.execute(
                """
                INSERT INTO student_chat_conversations (instance_id, title)
                SELECT DISTINCT instance_id, 'Tidligere chat'
                FROM student_chat_messages
                WHERE conversation_id IS NULL;
                """
            )
            cur.execute(
                """
                UPDATE student_chat_messages m
                SET conversation_id = c.id
                FROM student_chat_conversations c
                WHERE m.conversation_id IS NULL
                  AND c.instance_id = m.instance_id
                  AND c.title = 'Tidligere chat';
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_student_chat_messages_conversation
                ON student_chat_messages(conversation_id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS bot_instance_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    instance_id BIGINT NOT NULL REFERENCES bot_instances(id) ON DELETE CASCADE,
                    source_document_id BIGINT,
                    filename TEXT NOT NULL,
                    page_start INTEGER,
                    chunk_index INTEGER,
                    chunk_role TEXT NOT NULL DEFAULT 'content',
                    content TEXT NOT NULL,
                    embedding vector,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'bot_instance_chunks'
                      AND column_name = 'chunk_role'
                );
                """
            )
            has_instance_chunk_role = cur.fetchone()[0]
            if not has_instance_chunk_role:
                cur.execute(
                    "ALTER TABLE bot_instance_chunks ADD COLUMN chunk_role TEXT DEFAULT 'content';"
                )
            cur.execute(
                """
                UPDATE bot_instance_chunks
                SET chunk_role = 'content'
                WHERE chunk_role IS NULL OR chunk_role = '';
                """
            )
            cur.execute("ALTER TABLE bot_instance_chunks ALTER COLUMN chunk_role SET NOT NULL;")
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_bot_instance_chunks_instance_id
                ON bot_instance_chunks(instance_id);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_bot_instance_chunks_role
                ON bot_instance_chunks(instance_id, chunk_role);
                """
            )
            cur.execute(
                """
                UPDATE bot_instance_chunks
                SET chunk_role = 'reference'
                WHERE chunk_role <> 'reference'
                  AND (
                    content ~* '(references|bibliography|acknowledgements|declaration of conflicting interests|litteratur|referencer|kildeliste|works cited)'
                    OR content ~* '\\mdoi[:[:space:]]'
                    OR content ~* '\\([12][0-9]{3}\\).+\\([12][0-9]{3}\\)'
                    OR content ~ ';.*;.*;'
                  );
                """
            )
            cur.execute(
                """
                UPDATE bot_instance_chunks
                SET chunk_role = 'content'
                WHERE chunk_role = 'reference'
                  AND NOT (
                    content ~* '(references|bibliography|acknowledgements|declaration of conflicting interests|litteratur|referencer|kildeliste|works cited)'
                    OR content ~* '\\mdoi[:[:space:]]'
                    OR content ~* '\\([12][0-9]{3}\\).+\\([12][0-9]{3}\\)'
                    OR content ~ ';.*;.*;'
                  );
                """
            )
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.columns
                    WHERE table_name = 'ingest_jobs'
                      AND column_name = 'scan_mode'
                );
                """
            )
            has_scan_mode = cur.fetchone()[0]
            if not has_scan_mode:
                cur.execute(
                    """
                    ALTER TABLE ingest_jobs
                    ADD COLUMN scan_mode TEXT NOT NULL DEFAULT 'digital';
                    """
                )

            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ingest_jobs_course_id
                ON ingest_jobs(course_id);
                """
            )

            # Legacy migration path: existing deployments may have documents without course_id.
            cur.execute(
                """
                SELECT id FROM courses
                WHERE is_active = TRUE AND owner_username = %s
                LIMIT 1;
                """,
                (settings.auth_username,),
            )
            active_course = cur.fetchone()
            if active_course:
                active_course_id = active_course[0]
            else:
                cur.execute(
                    """
                    INSERT INTO courses (owner_username, title, description, is_active)
                    VALUES (%s, 'Legacy Course', 'Auto-created migration course', TRUE)
                    RETURNING id;
                    """
                    ,
                    (settings.auth_username,),
                )
                active_course_id = cur.fetchone()[0]

            cur.execute(
                "UPDATE documents SET course_id = %s WHERE course_id IS NULL;",
                (active_course_id,),
            )

            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = 'documents_course_id_fkey'
                );
                """
            )
            has_doc_course_fk = cur.fetchone()[0]
            if not has_doc_course_fk:
                cur.execute(
                    """
                    ALTER TABLE documents
                    ADD CONSTRAINT documents_course_id_fkey
                    FOREIGN KEY (course_id)
                    REFERENCES courses(id)
                    ON DELETE CASCADE;
                    """
                )

            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'documents' AND column_name = 'suggested_questions'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE documents ADD COLUMN suggested_questions TEXT;")

            cur.execute("ALTER TABLE documents ALTER COLUMN course_id SET NOT NULL;")
        conn.commit()


def _course_row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "id": row[0],
        "owner_username": row[1],
        "title": row[2],
        "description": row[3],
        "is_active": row[4],
        "is_locked": row[5],
        "created_at": row[6].isoformat() if isinstance(row[6], datetime) else row[6],
        "workspace_type": row[7] if len(row) > 7 else "teaching",
        "term_year": row[8] if len(row) > 8 else None,
        "term_season": row[9] if len(row) > 9 else None,
    }


def create_or_activate_course(
    conn: psycopg.Connection,
    owner_username: str,
    title: str,
    description: Optional[str],
    workspace_type: str = "teaching",
    term_year: Optional[int] = None,
    term_season: Optional[str] = None,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE courses SET is_active = FALSE WHERE is_active = TRUE AND owner_username = %s;",
            (owner_username,),
        )
        cur.execute(
            """
            INSERT INTO courses (owner_username, title, description, is_active, workspace_type,
                                 term_year, term_season)
            VALUES (%s, %s, %s, TRUE, %s, %s, %s)
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                   term_year, term_season;
            """,
            (owner_username, title, description, workspace_type, term_year, term_season),
        )
        row = cur.fetchone()
    return _course_row_to_dict(row)


def get_active_course(conn: psycopg.Connection, owner_username: str) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                   term_year, term_season
            FROM courses
            WHERE is_active = TRUE
              AND owner_username = %s
            LIMIT 1;
            """,
            (owner_username,),
        )
        row = cur.fetchone()
    return _course_row_to_dict(row) if row else None


def list_courses(conn: psycopg.Connection, owner_username: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                   term_year, term_season
            FROM courses
            WHERE owner_username = %s
            ORDER BY term_year DESC NULLS LAST,
                     CASE term_season WHEN 'autumn' THEN 2 WHEN 'spring' THEN 1 ELSE 0 END DESC,
                     created_at DESC;
            """,
            (owner_username,),
        )
        rows = cur.fetchall()
    return [_course_row_to_dict(row) for row in rows]


def update_course_info(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
    title: str,
    description: Optional[str],
) -> Optional[dict[str, Any]]:
    """Edit a course in place. Ownership is part of the WHERE."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE courses
            SET title = %s, description = %s
            WHERE id = %s AND owner_username = %s
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                      term_year, term_season;
            """,
            (title, description, course_id, owner_username),
        )
        row = cur.fetchone()
    return _course_row_to_dict(row) if row else None


def update_course_meta(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
    term_year: Optional[int],
    term_season: Optional[str],
    workspace_type: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Set the semester and kind of a course. Ownership is part of the WHERE."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE courses
            SET term_year = %s,
                term_season = %s,
                workspace_type = COALESCE(%s, workspace_type)
            WHERE id = %s AND owner_username = %s
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                      term_year, term_season;
            """,
            (term_year, term_season, workspace_type, course_id, owner_username),
        )
        row = cur.fetchone()
    return _course_row_to_dict(row) if row else None


def set_active_course_by_id(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM courses WHERE id = %s AND owner_username = %s;",
            (course_id, owner_username),
        )
        row = cur.fetchone()
        if not row:
            return None
        cur.execute(
            "UPDATE courses SET is_active = FALSE WHERE is_active = TRUE AND owner_username = %s;",
            (owner_username,),
        )
        cur.execute(
            "UPDATE courses SET is_active = TRUE WHERE id = %s AND owner_username = %s;",
            (course_id, owner_username),
        )
        cur.execute(
            """
            SELECT id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                   term_year, term_season
            FROM courses
            WHERE id = %s
              AND owner_username = %s;
            """,
            (course_id, owner_username),
        )
        course_row = cur.fetchone()
    return _course_row_to_dict(course_row) if course_row else None


def set_course_locked(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
    locked: bool,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE courses
            SET is_locked = %s
            WHERE id = %s
              AND owner_username = %s
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                   term_year, term_season;
            """,
            (locked, course_id, owner_username),
        )
        row = cur.fetchone()
    return _course_row_to_dict(row) if row else None


def count_active_instances_for_course(conn: psycopg.Connection, course_id: int) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM bot_instances
            WHERE source_course_id = %s
              AND is_active = TRUE;
            """,
            (course_id,),
        )
        return int(cur.fetchone()[0])


def delete_course(conn: psycopg.Connection, owner_username: str, course_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM courses
            WHERE id = %s
              AND owner_username = %s
            RETURNING id;
            """,
            (course_id, owner_username),
        )
        row = cur.fetchone()
    return bool(row)


def course_belongs_to_owner(conn: psycopg.Connection, course_id: int, owner_username: str) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT EXISTS(
                SELECT 1
                FROM courses
                WHERE id = %s
                  AND owner_username = %s
            );
            """,
            (course_id, owner_username),
        )
        return bool(cur.fetchone()[0])


def get_or_create_document(
    conn: psycopg.Connection,
    course_id: int,
    path: str,
    filename: str,
    source: Optional[str],
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (course_id, path, filename, source)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (path) DO UPDATE
            SET course_id = EXCLUDED.course_id,
                filename = EXCLUDED.filename,
                source = EXCLUDED.source
            RETURNING id;
            """,
            (course_id, path, filename, source),
        )
        doc_id = cur.fetchone()[0]
    return doc_id


def document_belongs_to_course(
    conn: psycopg.Connection,
    document_id: int,
    course_id: int,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT EXISTS(
                SELECT 1 FROM documents
                WHERE id = %s AND course_id = %s
            );
            """,
            (document_id, course_id),
        )
        return bool(cur.fetchone()[0])


def set_document_language(
    conn: psycopg.Connection,
    document_id: int,
    language: str,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents
            SET language = %s
            WHERE id = %s;
            """,
            (language, document_id),
        )


def list_documents_for_course(
    conn: psycopg.Connection,
    course_id: int,
) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.id, d.filename, d.path, d.language, d.created_at,
                   COALESCE(cn.chunk_count, 0) AS chunk_count,
                   ij.scan_mode,
                   d.display_name,
                   d.applies_to_all_blocks,
                   d.suggested_questions
            FROM documents d
            LEFT JOIN (
                SELECT document_id, COUNT(*) AS chunk_count
                FROM chunks
                GROUP BY document_id
            ) cn ON cn.document_id = d.id
            LEFT JOIN LATERAL (
                SELECT scan_mode
                FROM ingest_jobs
                WHERE document_id = d.id
                ORDER BY id DESC
                LIMIT 1
            ) ij ON TRUE
            WHERE d.course_id = %s
            ORDER BY d.created_at DESC;
            """,
            (course_id,),
        )
        rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "filename": row[1],
            "path": row[2],
            "language": row[3],
            "created_at": row[4].isoformat() if isinstance(row[4], datetime) else row[4],
            "chunk_count": row[5],
            "scan_mode": row[6] or "digital",
            "display_name": row[7],
            "applies_to_all_blocks": bool(row[8]),
            "suggested_questions": _decode_questions(row[9]),
        }
        for row in rows
    ]


def get_document(
    conn: psycopg.Connection,
    document_id: int,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, course_id, filename, path, language, source
            FROM documents
            WHERE id = %s;
            """,
            (document_id,),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "course_id": row[1],
        "filename": row[2],
        "path": row[3],
        "language": row[4],
        "source": row[5],
    }


def delete_document(
    conn: psycopg.Connection,
    document_id: int,
) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE id = %s;", (document_id,))


def get_course_prompt(
    conn: psycopg.Connection,
    course_id: int,
) -> Optional[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT editable_instructions
            FROM course_prompts
            WHERE course_id = %s
            LIMIT 1;
            """,
            (course_id,),
        )
        row = cur.fetchone()
    if not row:
        return None
    return row[0]


def upsert_course_prompt(
    conn: psycopg.Connection,
    course_id: int,
    editable_instructions: str,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO course_prompts (course_id, editable_instructions)
            VALUES (%s, %s)
            ON CONFLICT (course_id) DO UPDATE
            SET editable_instructions = EXCLUDED.editable_instructions,
                updated_at = NOW();
            """,
            (course_id, editable_instructions),
        )


def clear_chunks(conn: psycopg.Connection, document_id: int) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE document_id = %s;", (document_id,))


def insert_chunk(
    conn: psycopg.Connection,
    document_id: int,
    chunk_index: int,
    page_start: int,
    page_end: int,
    section_title: Optional[str],
    chunk_role: str,
    content: str,
    embedding: Optional[list[float]],
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chunks (
                document_id,
                chunk_index,
                page_start,
                page_end,
                section_title,
                chunk_role,
                content,
                embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """,
            (
                document_id,
                chunk_index,
                page_start,
                page_end,
                section_title,
                chunk_role,
                content,
                embedding,
            ),
        )


def create_ingest_job(
    conn: psycopg.Connection,
    course_id: int,
    path: str,
    scan_mode: str = "digital",
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO ingest_jobs (course_id, path, scan_mode, status, progress)
            VALUES (%s, %s, %s, 'queued', 0)
            RETURNING id;
            """,
            (course_id, path, scan_mode),
        )
        job_id = cur.fetchone()[0]
    return job_id


def update_ingest_job(
    conn: psycopg.Connection,
    job_id: int,
    *,
    status: str,
    progress: int,
    error: Optional[str] = None,
    document_id: Optional[int] = None,
) -> None:
    if status not in VALID_JOB_STATUSES:
        raise ValueError(f"Invalid job status: {status}")

    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE ingest_jobs
            SET status = %s,
                progress = %s,
                error = %s,
                document_id = COALESCE(%s, document_id),
                updated_at = NOW()
            WHERE id = %s;
            """,
            (status, progress, error, document_id, job_id),
        )


def get_ingest_job(conn: psycopg.Connection, job_id: int) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT j.id, j.course_id, j.document_id, j.path, j.scan_mode, j.status, j.progress, j.error,
                   j.created_at, j.updated_at, d.language,
                   COALESCE(cnt.chunk_count, 0) AS chunk_count
            FROM ingest_jobs j
            LEFT JOIN documents d ON d.id = j.document_id
            LEFT JOIN (
                SELECT document_id, COUNT(*) AS chunk_count
                FROM chunks
                GROUP BY document_id
            ) cnt ON cnt.document_id = d.id
            WHERE j.id = %s;
            """,
            (job_id,),
        )
        row = cur.fetchone()

    if not row:
        return None

    return {
        "id": row[0],
        "course_id": row[1],
        "document_id": row[2],
        "path": row[3],
        "scan_mode": row[4],
        "status": row[5],
        "progress": row[6],
        "error": row[7],
        "created_at": row[8].isoformat() if isinstance(row[8], datetime) else row[8],
        "updated_at": row[9].isoformat() if isinstance(row[9], datetime) else row[9],
        "document_language": row[10],
        "chunk_count": row[11],
    }


SPARRING_TITLE_CHARS = 60


def create_sparring_conversation(conn: psycopg.Connection, course_id: int, title: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO sparring_conversations (course_id, title) VALUES (%s, %s) RETURNING id;",
            (course_id, (title or "").strip()[:SPARRING_TITLE_CHARS]),
        )
        return int(cur.fetchone()[0])


def add_sparring_messages(
    conn: psycopg.Connection,
    conversation_id: int,
    turns: list[tuple[str, str]],
) -> None:
    with conn.cursor() as cur:
        for role, content in turns:
            cur.execute(
                "INSERT INTO sparring_messages (conversation_id, role, content) VALUES (%s, %s, %s);",
                (conversation_id, role, content),
            )
        cur.execute(
            "UPDATE sparring_conversations SET updated_at = NOW() WHERE id = %s;",
            (conversation_id,),
        )


def list_sparring_conversations(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.updated_at, COUNT(m.id)
            FROM sparring_conversations c
            LEFT JOIN sparring_messages m ON m.conversation_id = c.id
            WHERE c.course_id = %s
            GROUP BY c.id
            ORDER BY c.updated_at DESC;
            """,
            (course_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "title": r[1],
            "updated_at": r[2].isoformat() if isinstance(r[2], datetime) else r[2],
            "message_count": r[3],
        }
        for r in rows
    ]


def get_sparring_conversation(
    conn: psycopg.Connection,
    course_id: int,
    conversation_id: int,
) -> Optional[list[dict[str, str]]]:
    """None when the conversation is not this course's -- the course scope is
    the authorisation check, so it belongs in the query."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM sparring_conversations WHERE id = %s AND course_id = %s;",
            (conversation_id, course_id),
        )
        if cur.fetchone() is None:
            return None
        cur.execute(
            """
            SELECT role, content FROM sparring_messages
            WHERE conversation_id = %s ORDER BY id;
            """,
            (conversation_id,),
        )
        return [{"role": r[0], "content": r[1]} for r in cur.fetchall()]


def rename_sparring_conversation(
    conn: psycopg.Connection,
    course_id: int,
    conversation_id: int,
    title: str,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE sparring_conversations SET title = %s WHERE id = %s AND course_id = %s;",
            ((title or "").strip()[:SPARRING_TITLE_CHARS], conversation_id, course_id),
        )
        return cur.rowcount > 0


def delete_sparring_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM sparring_conversations WHERE id = %s AND course_id = %s;",
            (conversation_id, course_id),
        )
        return cur.rowcount > 0


def insert_usage_event(
    conn: psycopg.Connection,
    username: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    duration_seconds: float = 0.0,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO usage_events
                (username, provider, input_tokens, output_tokens, cost_usd, duration_seconds)
            VALUES (%s, %s, %s, %s, %s, %s);
            """,
            (
                username,
                provider,
                int(input_tokens),
                int(output_tokens),
                float(cost_usd),
                float(duration_seconds),
            ),
        )


def summarise_usage(
    conn: psycopg.Connection,
    username: str,
    since: Optional[datetime] = None,
) -> dict[str, Any]:
    """Totals per provider, optionally from a point in time."""
    where = "WHERE username = %s"
    params: list[Any] = [username]
    if since is not None:
        where += " AND created_at >= %s"
        params.append(since)
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT provider,
                   COALESCE(SUM(input_tokens), 0),
                   COALESCE(SUM(output_tokens), 0),
                   COALESCE(SUM(cost_usd), 0),
                   COUNT(*),
                   COALESCE(SUM(duration_seconds), 0)
            FROM usage_events
            {where}
            GROUP BY provider;
            """,
            tuple(params),
        )
        rows = cur.fetchall()
    totals = {
        "local_tokens": 0,
        "remote_tokens": 0,
        "remote_cost_usd": 0.0,
        "requests": 0,
        "seconds": 0.0,
    }
    for provider, inp, out, cost, count, seconds in rows:
        key = "remote" if provider == "openrouter" else "local"
        totals[f"{key}_tokens"] += int(inp) + int(out)
        if key == "remote":
            totals["remote_cost_usd"] += float(cost)
        totals["requests"] += int(count)
        totals["seconds"] += float(seconds or 0.0)
    return totals


def create_chat_conversation(conn: psycopg.Connection, course_id: int, title: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO chat_conversations (course_id, title) VALUES (%s, %s) RETURNING id;",
            (course_id, (title or "").strip()[:SPARRING_TITLE_CHARS]),
        )
        return int(cur.fetchone()[0])


def list_chat_conversations(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.updated_at, COUNT(m.id)
            FROM chat_conversations c
            LEFT JOIN chat_messages m ON m.conversation_id = c.id
            WHERE c.course_id = %s
            GROUP BY c.id
            ORDER BY c.updated_at DESC;
            """,
            (course_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "title": r[1],
            "updated_at": r[2].isoformat() if isinstance(r[2], datetime) else r[2],
            "message_count": r[3],
        }
        for r in rows
    ]


def get_chat_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int
) -> Optional[list[dict[str, Any]]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM chat_conversations WHERE id = %s AND course_id = %s;",
            (conversation_id, course_id),
        )
        if cur.fetchone() is None:
            return None
        cur.execute(
            "SELECT id, role, content, created_at FROM chat_messages WHERE conversation_id = %s ORDER BY id;",
            (conversation_id,),
        )
        return [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "created_at": r[3].isoformat() if isinstance(r[3], datetime) else r[3],
            }
            for r in cur.fetchall()
        ]


def rename_chat_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int, title: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE chat_conversations SET title = %s WHERE id = %s AND course_id = %s;",
            ((title or "").strip()[:SPARRING_TITLE_CHARS], conversation_id, course_id),
        )
        return cur.rowcount > 0


def delete_chat_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chat_conversations WHERE id = %s AND course_id = %s;",
            (conversation_id, course_id),
        )
        return cur.rowcount > 0


def insert_chat_message(
    conn: psycopg.Connection,
    course_id: int,
    role: str,
    content: str,
    conversation_id: Optional[int] = None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chat_messages (course_id, role, content, conversation_id)
            VALUES (%s, %s, %s, %s);
            """,
            (course_id, role, content, conversation_id),
        )
        if conversation_id is not None:
            cur.execute(
                "UPDATE chat_conversations SET updated_at = NOW() WHERE id = %s;",
                (conversation_id,),
            )


def list_chat_messages_for_course(
    conn: psycopg.Connection,
    course_id: int,
    limit: int = 100,
) -> list[dict[str, Any]]:
    capped_limit = max(1, min(limit, 500))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, role, content, created_at
            FROM chat_messages
            WHERE course_id = %s
            ORDER BY created_at ASC
            LIMIT %s;
            """,
            (course_id, capped_limit),
        )
        rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "role": row[1],
            "content": row[2],
            "created_at": row[3].isoformat() if isinstance(row[3], datetime) else row[3],
        }
        for row in rows
    ]


def delete_chat_messages_for_course(conn: psycopg.Connection, course_id: int) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM chat_messages
            WHERE course_id = %s
            RETURNING id;
            """,
            (course_id,),
        )
        rows = cur.fetchall()
    return len(rows)


def create_student_conversation(conn: psycopg.Connection, instance_id: int, title: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO student_chat_conversations (instance_id, title) VALUES (%s, %s) RETURNING id;",
            (instance_id, (title or "").strip()[:SPARRING_TITLE_CHARS]),
        )
        return int(cur.fetchone()[0])


def list_student_conversations(conn: psycopg.Connection, instance_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.updated_at, COUNT(m.id)
            FROM student_chat_conversations c
            LEFT JOIN student_chat_messages m ON m.conversation_id = c.id
            WHERE c.instance_id = %s
            GROUP BY c.id
            ORDER BY c.updated_at DESC;
            """,
            (instance_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "title": r[1],
            "updated_at": r[2].isoformat() if isinstance(r[2], datetime) else r[2],
            "message_count": r[3],
        }
        for r in rows
    ]


def get_student_conversation(
    conn: psycopg.Connection, instance_id: int, conversation_id: int
) -> Optional[list[dict[str, Any]]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM student_chat_conversations WHERE id = %s AND instance_id = %s;",
            (conversation_id, instance_id),
        )
        if cur.fetchone() is None:
            return None
        cur.execute(
            "SELECT id, role, content, created_at FROM student_chat_messages WHERE conversation_id = %s ORDER BY id;",
            (conversation_id,),
        )
        return [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "created_at": r[3].isoformat() if isinstance(r[3], datetime) else r[3],
            }
            for r in cur.fetchall()
        ]


def rename_student_conversation(
    conn: psycopg.Connection, instance_id: int, conversation_id: int, title: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE student_chat_conversations SET title = %s WHERE id = %s AND instance_id = %s;",
            ((title or "").strip()[:SPARRING_TITLE_CHARS], conversation_id, instance_id),
        )
        return cur.rowcount > 0


def delete_student_conversation(
    conn: psycopg.Connection, instance_id: int, conversation_id: int
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM student_chat_conversations WHERE id = %s AND instance_id = %s;",
            (conversation_id, instance_id),
        )
        return cur.rowcount > 0


def insert_student_chat_message(
    conn: psycopg.Connection,
    instance_id: int,
    role: str,
    content: str,
    conversation_id: Optional[int] = None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO student_chat_messages (instance_id, role, content, conversation_id)
            VALUES (%s, %s, %s, %s);
            """,
            (instance_id, role, content, conversation_id),
        )
        if conversation_id is not None:
            cur.execute(
                "UPDATE student_chat_conversations SET updated_at = NOW() WHERE id = %s;",
                (conversation_id,),
            )


def list_student_chat_messages_for_instance(
    conn: psycopg.Connection,
    instance_id: int,
    limit: int = 100,
) -> list[dict[str, Any]]:
    capped_limit = max(1, min(limit, 500))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, role, content, created_at
            FROM student_chat_messages
            WHERE instance_id = %s
            ORDER BY created_at ASC
            LIMIT %s;
            """,
            (instance_id, capped_limit),
        )
        rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "role": row[1],
            "content": row[2],
            "created_at": row[3].isoformat() if isinstance(row[3], datetime) else row[3],
        }
        for row in rows
    ]


def delete_student_chat_messages_for_instance(conn: psycopg.Connection, instance_id: int) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM student_chat_messages
            WHERE instance_id = %s
            RETURNING id;
            """,
            (instance_id,),
        )
        rows = cur.fetchall()
    return len(rows)


def create_bot_instance(
    conn: psycopg.Connection,
    owner_username: str,
    source_course_id: int,
    name: str,
    instance_code: str,
    password_hash: str,
    editable_instructions_snapshot: str,
    locked_safety_block_snapshot: str,
    effective_system_prompt_snapshot: str,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bot_instances (
                owner_username,
                source_course_id,
                name,
                instance_code,
                password_hash,
                is_active,
                editable_instructions_snapshot,
                locked_safety_block_snapshot,
                effective_system_prompt_snapshot
            )
            VALUES (%s, %s, %s, %s, %s, TRUE, %s, %s, %s)
            RETURNING id, owner_username, source_course_id, name, instance_code, is_active, created_at, published_at;
            """,
            (
                owner_username,
                source_course_id,
                name,
                instance_code,
                password_hash,
                editable_instructions_snapshot,
                locked_safety_block_snapshot,
                effective_system_prompt_snapshot,
            ),
        )
        row = cur.fetchone()
    return {
        "id": row[0],
        "owner_username": row[1],
        "source_course_id": row[2],
        "name": row[3],
        "instance_code": row[4],
        "is_active": row[5],
        "created_at": row[6].isoformat() if isinstance(row[6], datetime) else row[6],
        "published_at": row[7].isoformat() if isinstance(row[7], datetime) else row[7],
    }


def update_document_display_name(
    conn: psycopg.Connection,
    course_id: int,
    document_id: int,
    display_name: Optional[str],
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents
            SET display_name = %s
            WHERE id = %s
              AND course_id = %s
            RETURNING id;
            """,
            (display_name, document_id, course_id),
        )
        row = cur.fetchone()
    return bool(row)


def copy_course_chunks_to_instance(
    conn: psycopg.Connection,
    source_course_id: int,
    instance_id: int,
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bot_instance_chunks (
                instance_id,
                source_document_id,
                filename,
                page_start,
                chunk_index,
                chunk_role,
                content,
                embedding
            )
            SELECT
                %s,
                d.id,
                COALESCE(NULLIF(d.display_name, ''), d.filename),
                c.page_start,
                c.chunk_index,
                c.chunk_role,
                c.content,
                c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.course_id = %s
            RETURNING id;
            """,
            (instance_id, source_course_id),
        )
        rows = cur.fetchall()
    return len(rows)


def list_bot_instances_for_owner(conn: psycopg.Connection, owner_username: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                i.id,
                i.owner_username,
                i.source_course_id,
                i.name,
                i.instance_code,
                i.is_active,
                i.created_at,
                i.published_at,
                COALESCE(cnt.chunk_count, 0) AS chunk_count
            FROM bot_instances i
            LEFT JOIN (
                SELECT instance_id, COUNT(*) AS chunk_count
                FROM bot_instance_chunks
                GROUP BY instance_id
            ) cnt ON cnt.instance_id = i.id
            WHERE i.owner_username = %s
            ORDER BY i.published_at DESC;
            """,
            (owner_username,),
        )
        rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "owner_username": row[1],
            "source_course_id": row[2],
            "name": row[3],
            "instance_code": row[4],
            "is_active": row[5],
            "created_at": row[6].isoformat() if isinstance(row[6], datetime) else row[6],
            "published_at": row[7].isoformat() if isinstance(row[7], datetime) else row[7],
            "chunk_count": row[8],
        }
        for row in rows
    ]


def get_bot_instance_for_owner(
    conn: psycopg.Connection,
    instance_id: int,
    owner_username: str,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                i.id,
                i.owner_username,
                i.source_course_id,
                i.name,
                i.instance_code,
                i.password_hash,
                i.is_active,
                i.editable_instructions_snapshot,
                i.locked_safety_block_snapshot,
                i.effective_system_prompt_snapshot,
                i.created_at,
                i.published_at,
                COALESCE(cnt.chunk_count, 0) AS chunk_count
            FROM bot_instances i
            LEFT JOIN (
                SELECT instance_id, COUNT(*) AS chunk_count
                FROM bot_instance_chunks
                GROUP BY instance_id
            ) cnt ON cnt.instance_id = i.id
            WHERE i.id = %s
              AND i.owner_username = %s
            LIMIT 1;
            """,
            (instance_id, owner_username),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "owner_username": row[1],
        "source_course_id": row[2],
        "name": row[3],
        "instance_code": row[4],
        "password_hash": row[5],
        "is_active": row[6],
        "editable_instructions_snapshot": row[7],
        "locked_safety_block_snapshot": row[8],
        "effective_system_prompt_snapshot": row[9],
        "created_at": row[10].isoformat() if isinstance(row[10], datetime) else row[10],
        "published_at": row[11].isoformat() if isinstance(row[11], datetime) else row[11],
        "chunk_count": row[12],
    }


def set_bot_instance_status(
    conn: psycopg.Connection,
    instance_id: int,
    owner_username: str,
    is_active: bool,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE bot_instances
            SET is_active = %s
            WHERE id = %s
              AND owner_username = %s
            RETURNING id;
            """,
            (is_active, instance_id, owner_username),
        )
        row = cur.fetchone()
        if not row:
            return None
    return get_bot_instance_for_owner(conn, instance_id, owner_username)


def get_bot_instance_by_code(conn: psycopg.Connection, instance_code: str) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                i.id,
                i.owner_username,
                i.source_course_id,
                i.name,
                i.instance_code,
                i.password_hash,
                i.is_active,
                i.editable_instructions_snapshot,
                i.locked_safety_block_snapshot,
                i.effective_system_prompt_snapshot,
                i.created_at,
                i.published_at,
                COALESCE(cnt.chunk_count, 0) AS chunk_count
            FROM bot_instances i
            LEFT JOIN (
                SELECT instance_id, COUNT(*) AS chunk_count
                FROM bot_instance_chunks
                GROUP BY instance_id
            ) cnt ON cnt.instance_id = i.id
            WHERE i.instance_code = %s
            LIMIT 1;
            """,
            (instance_code,),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "owner_username": row[1],
        "source_course_id": row[2],
        "name": row[3],
        "instance_code": row[4],
        "password_hash": row[5],
        "is_active": row[6],
        "editable_instructions_snapshot": row[7],
        "locked_safety_block_snapshot": row[8],
        "effective_system_prompt_snapshot": row[9],
        "created_at": row[10].isoformat() if isinstance(row[10], datetime) else row[10],
        "published_at": row[11].isoformat() if isinstance(row[11], datetime) else row[11],
        "chunk_count": row[12],
    }


def get_bot_instance_by_id(conn: psycopg.Connection, instance_id: int) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                i.id,
                i.owner_username,
                i.source_course_id,
                i.name,
                i.instance_code,
                i.password_hash,
                i.is_active,
                i.editable_instructions_snapshot,
                i.locked_safety_block_snapshot,
                i.effective_system_prompt_snapshot,
                i.created_at,
                i.published_at,
                COALESCE(cnt.chunk_count, 0) AS chunk_count
            FROM bot_instances i
            LEFT JOIN (
                SELECT instance_id, COUNT(*) AS chunk_count
                FROM bot_instance_chunks
                GROUP BY instance_id
            ) cnt ON cnt.instance_id = i.id
            WHERE i.id = %s
            LIMIT 1;
            """,
            (instance_id,),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "owner_username": row[1],
        "source_course_id": row[2],
        "name": row[3],
        "instance_code": row[4],
        "password_hash": row[5],
        "is_active": row[6],
        "editable_instructions_snapshot": row[7],
        "locked_safety_block_snapshot": row[8],
        "effective_system_prompt_snapshot": row[9],
        "created_at": row[10].isoformat() if isinstance(row[10], datetime) else row[10],
        "published_at": row[11].isoformat() if isinstance(row[11], datetime) else row[11],
        "chunk_count": row[12],
    }


def delete_bot_instance(
    conn: psycopg.Connection,
    instance_id: int,
    owner_username: str,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM bot_instances
            WHERE id = %s
              AND owner_username = %s
            RETURNING id;
            """,
            (instance_id, owner_username),
        )
        row = cur.fetchone()
    return bool(row)


def list_bot_instance_documents(conn: psycopg.Connection, instance_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                filename,
                COUNT(*) AS chunk_count
            FROM bot_instance_chunks
            WHERE instance_id = %s
            GROUP BY filename
            ORDER BY filename ASC;
            """,
            (instance_id,),
        )
        rows = cur.fetchall()
    return [{"filename": row[0], "chunk_count": row[1]} for row in rows]


def create_exercise(
    conn: psycopg.Connection,
    course_id: int,
    title: str,
    exercise_type: str,
    params: Optional[dict[str, Any]],
    content: str,
) -> dict[str, Any]:
    import json as _json

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO exercises (course_id, title, exercise_type, params, content)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, course_id, title, exercise_type, content, created_at;
            """,
            (course_id, title, exercise_type, _json.dumps(params or {}), content),
        )
        row = cur.fetchone()
    return {
        "id": row[0],
        "course_id": row[1],
        "title": row[2],
        "exercise_type": row[3],
        "content": row[4],
        "created_at": row[5].isoformat() if isinstance(row[5], datetime) else row[5],
    }


def list_exercises_for_course(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, course_id, title, exercise_type, content, created_at
            FROM exercises
            WHERE course_id = %s
            ORDER BY created_at DESC;
            """,
            (course_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": row[0],
            "course_id": row[1],
            "title": row[2],
            "exercise_type": row[3],
            "content": row[4],
            "created_at": row[5].isoformat() if isinstance(row[5], datetime) else row[5],
        }
        for row in rows
    ]


def rename_exercise(
    conn: psycopg.Connection, course_id: int, exercise_id: int, title: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE exercises
            SET title = %s
            WHERE id = %s
              AND course_id = %s
            RETURNING id;
            """,
            ((title or "").strip()[:200], exercise_id, course_id),
        )
        return bool(cur.fetchone())


def delete_exercise(conn: psycopg.Connection, course_id: int, exercise_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM exercises
            WHERE id = %s
              AND course_id = %s
            RETURNING id;
            """,
            (exercise_id, course_id),
        )
        row = cur.fetchone()
    return bool(row)


def get_llm_settings(conn: psycopg.Connection) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT provider, chat_model, api_key_encrypted, api_key_hint, updated_by, updated_at
            FROM llm_settings
            WHERE id = 1;
            """
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "provider": row[0],
        "chat_model": row[1],
        "api_key_encrypted": row[2],
        "api_key_hint": row[3],
        "updated_by": row[4],
        "updated_at": row[5].isoformat() if isinstance(row[5], datetime) else row[5],
    }


def upsert_llm_settings(
    conn: psycopg.Connection,
    provider: str,
    chat_model: Optional[str],
    updated_by: str,
    api_key_encrypted: Optional[str] = None,
    api_key_hint: Optional[str] = None,
    replace_key: bool = False,
) -> dict[str, Any]:
    """Persist provider selection. The stored key is only overwritten when
    replace_key is True, so saving a model change keeps the existing key."""
    with conn.cursor() as cur:
        if replace_key:
            cur.execute(
                """
                INSERT INTO llm_settings (id, provider, chat_model, api_key_encrypted, api_key_hint, updated_by, updated_at)
                VALUES (1, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (id) DO UPDATE SET
                    provider = EXCLUDED.provider,
                    chat_model = EXCLUDED.chat_model,
                    api_key_encrypted = EXCLUDED.api_key_encrypted,
                    api_key_hint = EXCLUDED.api_key_hint,
                    updated_by = EXCLUDED.updated_by,
                    updated_at = NOW()
                RETURNING provider, chat_model, api_key_encrypted, api_key_hint, updated_by, updated_at;
                """,
                (provider, chat_model, api_key_encrypted, api_key_hint, updated_by),
            )
        else:
            cur.execute(
                """
                INSERT INTO llm_settings (id, provider, chat_model, updated_by, updated_at)
                VALUES (1, %s, %s, %s, NOW())
                ON CONFLICT (id) DO UPDATE SET
                    provider = EXCLUDED.provider,
                    chat_model = EXCLUDED.chat_model,
                    updated_by = EXCLUDED.updated_by,
                    updated_at = NOW()
                RETURNING provider, chat_model, api_key_encrypted, api_key_hint, updated_by, updated_at;
                """,
                (provider, chat_model, updated_by),
            )
        row = cur.fetchone()
    return {
        "provider": row[0],
        "chat_model": row[1],
        "api_key_encrypted": row[2],
        "api_key_hint": row[3],
        "updated_by": row[4],
        "updated_at": row[5].isoformat() if isinstance(row[5], datetime) else row[5],
    }


def clear_llm_api_key(conn: psycopg.Connection) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE llm_settings
            SET api_key_encrypted = NULL,
                api_key_hint = NULL,
                provider = 'ollama',
                chat_model = NULL,
                updated_at = NOW()
            WHERE id = 1
            RETURNING id;
            """
        )
        row = cur.fetchone()
    return bool(row)


def sample_document_chunks(
    conn: psycopg.Connection,
    document_id: int,
    limit: int = 3,
) -> list[str]:
    """A few content chunks spread across the document.

    Taking the first N would sample title pages and tables of contents, which
    produce questions about the document's front matter rather than its
    argument.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT content
            FROM (
                SELECT content, chunk_index, bucket,
                       ROW_NUMBER() OVER (PARTITION BY bucket ORDER BY chunk_index) AS rn
                FROM (
                    SELECT content, chunk_index,
                           NTILE(%s) OVER (ORDER BY chunk_index) AS bucket
                    FROM chunks
                    WHERE document_id = %s
                      AND chunk_role = 'content'
                      AND length(content) > 400
                ) buckets
            ) spread
            WHERE rn = 1
            ORDER BY chunk_index;
            """,
            (limit, document_id),
        )
        return [row[0] for row in cur.fetchall()]


def course_has_suggestions(conn: psycopg.Connection, course_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM documents
                WHERE course_id = %s AND suggested_questions IS NOT NULL
            );
            """,
            (course_id,),
        )
        return bool(cur.fetchone()[0])


def set_document_questions(
    conn: psycopg.Connection,
    document_id: int,
    questions: list[str],
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE documents SET suggested_questions = %s WHERE id = %s;",
            (json.dumps(questions, ensure_ascii=False) if questions else None, document_id),
        )


def get_document_questions(conn: psycopg.Connection, document_id: int) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT suggested_questions FROM documents WHERE id = %s;", (document_id,))
        row = cur.fetchone()
    return _decode_questions(row[0]) if row else []


def _decode_questions(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return [str(q) for q in value] if isinstance(value, list) else []


def get_chunk_content(conn: psycopg.Connection, document_id: int, chunk_index: int) -> Optional[str]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT content FROM chunks WHERE document_id = %s AND chunk_index = %s LIMIT 1;",
            (document_id, chunk_index),
        )
        row = cur.fetchone()
    return row[0] if row else None


def get_instance_chunk_content(
    conn: psycopg.Connection,
    instance_id: int,
    source_document_id: int,
    chunk_index: int,
) -> Optional[str]:
    """Only return a passage that is actually part of this instance's corpus."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT content
            FROM bot_instance_chunks
            WHERE instance_id = %s
              AND source_document_id = %s
              AND chunk_index = %s
            LIMIT 1;
            """,
            (instance_id, source_document_id, chunk_index),
        )
        row = cur.fetchone()
    return row[0] if row else None


def _block_row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "id": row[0],
        "course_id": row[1],
        "name": row[2],
        "goal": row[3],
        "position": row[4],
        "created_at": row[5].isoformat() if isinstance(row[5], datetime) else row[5],
    }


def list_blocks_for_course(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT b.id, b.course_id, b.name, b.goal, b.position, b.created_at,
                   COALESCE(ARRAY_AGG(bd.document_id) FILTER (WHERE bd.document_id IS NOT NULL), '{}')
            FROM course_blocks b
            LEFT JOIN block_documents bd ON bd.block_id = b.id
            WHERE b.course_id = %s
            GROUP BY b.id
            ORDER BY b.position ASC, b.id ASC;
            """,
            (course_id,),
        )
        rows = cur.fetchall()
    blocks = []
    for row in rows:
        item = _block_row_to_dict(row[:6])
        item["document_ids"] = list(row[6] or [])
        blocks.append(item)
    return blocks


def create_block(
    conn: psycopg.Connection,
    course_id: int,
    name: str,
    goal: Optional[str] = None,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 FROM course_blocks WHERE course_id = %s;",
            (course_id,),
        )
        position = cur.fetchone()[0]
        cur.execute(
            """
            INSERT INTO course_blocks (course_id, name, goal, position)
            VALUES (%s, %s, %s, %s)
            RETURNING id, course_id, name, goal, position, created_at;
            """,
            (course_id, name, goal, position),
        )
        row = cur.fetchone()
    item = _block_row_to_dict(row)
    item["document_ids"] = []
    return item


def update_block(
    conn: psycopg.Connection,
    block_id: int,
    course_id: int,
    name: Optional[str] = None,
    goal: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE course_blocks
            SET name = COALESCE(%s, name),
                goal = COALESCE(%s, goal)
            WHERE id = %s AND course_id = %s
            RETURNING id, course_id, name, goal, position, created_at;
            """,
            (name, goal, block_id, course_id),
        )
        row = cur.fetchone()
    return _block_row_to_dict(row) if row else None


def delete_block(conn: psycopg.Connection, block_id: int, course_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM course_blocks WHERE id = %s AND course_id = %s RETURNING id;",
            (block_id, course_id),
        )
        return bool(cur.fetchone())


def set_block_documents(
    conn: psycopg.Connection,
    block_id: int,
    course_id: int,
    document_ids: list[int],
) -> Optional[list[int]]:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM course_blocks WHERE id = %s AND course_id = %s;", (block_id, course_id))
        if not cur.fetchone():
            return None
        cur.execute("DELETE FROM block_documents WHERE block_id = %s;", (block_id,))
        if document_ids:
            # Only accept documents that belong to the same course.
            cur.execute(
                """
                INSERT INTO block_documents (block_id, document_id)
                SELECT %s, d.id FROM documents d
                WHERE d.id = ANY(%s) AND d.course_id = %s
                RETURNING document_id;
                """,
                (block_id, list(document_ids), course_id),
            )
            return [r[0] for r in cur.fetchall()]
        return []


def set_document_applies_to_all(
    conn: psycopg.Connection,
    document_id: int,
    course_id: int,
    applies: bool,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents SET applies_to_all_blocks = %s
            WHERE id = %s AND course_id = %s
            RETURNING id;
            """,
            (applies, document_id, course_id),
        )
        return bool(cur.fetchone())


def resolve_block_document_ids(conn: psycopg.Connection, block_id: int, course_id: int) -> list[int]:
    """Documents in a block: those explicitly attached plus any marked as
    applying to every block (e.g. a core textbook)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT d.id
            FROM documents d
            LEFT JOIN block_documents bd ON bd.document_id = d.id AND bd.block_id = %s
            WHERE d.course_id = %s
              AND (bd.document_id IS NOT NULL OR d.applies_to_all_blocks = TRUE)
            ORDER BY d.id;
            """,
            (block_id, course_id),
        )
        return [r[0] for r in cur.fetchall()]


def copy_block_chunks_to_instance(
    conn: psycopg.Connection,
    source_course_id: int,
    instance_id: int,
    block_id: int,
) -> int:
    """Freeze only the documents belonging to one teaching block."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bot_instance_chunks (
                instance_id, source_document_id, filename,
                page_start, chunk_index, chunk_role, content, embedding
            )
            SELECT
                %s, d.id,
                COALESCE(NULLIF(d.display_name, ''), d.filename),
                c.page_start, c.chunk_index, c.chunk_role, c.content, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            LEFT JOIN block_documents bd ON bd.document_id = d.id AND bd.block_id = %s
            WHERE d.course_id = %s
              AND (bd.document_id IS NOT NULL OR d.applies_to_all_blocks = TRUE)
            RETURNING id;
            """,
            (instance_id, block_id, source_course_id),
        )
        return len(cur.fetchall())


def list_libraries(conn: psycopg.Connection) -> list[dict[str, Any]]:
    """Shared reference collections, available to every teacher."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.description,
                   COUNT(DISTINCT d.id) AS document_count,
                   COUNT(ch.id) AS chunk_count
            FROM courses c
            LEFT JOIN documents d ON d.course_id = c.id
            LEFT JOIN chunks ch ON ch.document_id = d.id
            WHERE c.is_library = TRUE
            GROUP BY c.id
            ORDER BY c.title;
            """
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "title": r[1],
            "description": r[2],
            "document_count": r[3],
            "chunk_count": r[4],
        }
        for r in rows
    ]


def set_course_is_library(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
    is_library: bool,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE courses SET is_library = %s
            WHERE id = %s AND owner_username = %s
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                   term_year, term_season;
            """,
            (is_library, course_id, owner_username),
        )
        row = cur.fetchone()
    return _course_row_to_dict(row) if row else None


def library_exists(conn: psycopg.Connection, library_course_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS(SELECT 1 FROM courses WHERE id = %s AND is_library = TRUE);",
            (library_course_id,),
        )
        return bool(cur.fetchone()[0])


def set_instance_library(
    conn: psycopg.Connection,
    instance_id: int,
    library_course_id: Optional[int],
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE bot_instances SET library_course_id = %s WHERE id = %s;",
            (library_course_id, instance_id),
        )


def get_shared_library_id(conn: psycopg.Connection) -> Optional[int]:
    """The shared lookup collection students can switch on themselves.

    Chosen by lowest id so the answer is stable rather than dependent on
    insertion order; in practice there is one, the PPL literature.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM courses WHERE is_library = TRUE ORDER BY id LIMIT 1;")
        row = cur.fetchone()
    return int(row[0]) if row else None


def get_instance_library_id(conn: psycopg.Connection, instance_id: int) -> Optional[int]:
    with conn.cursor() as cur:
        cur.execute("SELECT library_course_id FROM bot_instances WHERE id = %s;", (instance_id,))
        row = cur.fetchone()
    return row[0] if row and row[0] else None


def document_in_library(conn: psycopg.Connection, document_id: int, library_course_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT EXISTS(SELECT 1 FROM documents WHERE id = %s AND course_id = %s);",
            (document_id, library_course_id),
        )
        return bool(cur.fetchone()[0])
