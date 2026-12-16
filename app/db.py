from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from secrets import token_urlsafe
from typing import Any, Optional

import psycopg
from pgvector.psycopg import register_vector

from .config import Settings

# A text whose name says it is slides: 'Slides_25-11.pdf', 'Lecture slides
# week 3', a PowerPoint. Slides are often PDFs, so the extension is not enough.
# Not 'presentation': Goffman's 'The Presentation of Self' is a book.
SLIDES_NAME_SQL = r"(^|[^[:alpha:]])(slides?|powerpoint|ppt|pptx)([^[:alpha:]]|$)"
_SLIDES_NAME = re.compile(r"(?<![^\W\d_])(slides?|powerpoint|ppt|pptx)(?![^\W\d_])", re.I)


def looks_like_slides(name: Optional[str]) -> bool:
    text = re.sub(r"[_\-.]+", " ", str(name or ""))
    return bool(_SLIDES_NAME.search(text))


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
            # Made here, next to courses, because migrations further down add
            # columns to it: a fresh database must have the table by then.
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
            # What reading the file amounted to: pages read, pages turned
            # upright, pages skipped as front matter or unreadable. Shown to
            # the teacher beside the document.
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS ingest_report TEXT;")
            # "Mit bibliotek": the same file in several courses is recognised by
            # its content, and a text keeps its reference -- author, year,
            # title -- wherever it is used. ref_source says whether RUCAI
            # guessed it ('ai') or the teacher wrote or approved it ('teacher').
            for column in ("file_sha256", "ref_title", "ref_authors", "ref_year", "ref_source"):
                cur.execute(f"ALTER TABLE documents ADD COLUMN IF NOT EXISTS {column} TEXT;")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_sha ON documents(file_sha256);")
            # The Zotero item a text was fetched from: fetching the same
            # collection again finds it, and the reference came from Zotero.
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS zotero_key TEXT;")
            # A teacher's Zotero connection: their key, stored encrypted,
            # and whose library it opens.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS zotero_accounts (
                    username TEXT PRIMARY KEY,
                    zotero_user_id TEXT NOT NULL,
                    zotero_username TEXT,
                    api_key_encrypted TEXT NOT NULL,
                    api_key_hint TEXT,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            # 'material' is literature to answer from; 'draft' is a group's own
            # text, uploaded for supervision feedback. A draft's passages are
            # stored with the role 'draft', which every search leaves out, so
            # it can never come back to the group as a source.
            cur.execute(
                "ALTER TABLE documents ADD COLUMN IF NOT EXISTS kind TEXT NOT NULL DEFAULT 'material';"
            )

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
            # Word search beside the meaning search (see keyword_query in
            # app/search.py). The expression must match the queries exactly
            # for the index to be used.
            cur.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector "
                "GENERATED ALWAYS AS (to_tsvector('simple', coalesce(content, ''))) STORED;"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_content_fts_col ON chunks USING GIN (content_tsv);"
            )
            # Roles are no longer rewritten here. This used to re-mark every chunk
            # containing the word "litteratur" as a reference list on each start,
            # which hid most of some set texts from the model and would undo any
            # reclassification. Roles are set at ingestion (app/content_roles.py)
            # and existing data is reclassified with tools/reclassify_chunks.py.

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
            # A draft's job is told apart from a text's (see documents.kind).
            cur.execute("ALTER TABLE ingest_jobs ADD COLUMN IF NOT EXISTS kind TEXT;")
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
            # The sources an answer was given with, so its [1], [2] still
            # open the passages when the conversation is opened again. NULL
            # for answers saved before 2026-11-30.
            cur.execute("ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS answer_data JSONB;")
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
            # What RUCAI prepared for a supervisor: a starter package before
            # the first meeting ('kickoff') or feedback on a draft ('feedback').
            # Kept, so the next meeting can build on the last one instead of
            # starting from nothing.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS supervision_notes (
                    id BIGSERIAL PRIMARY KEY,
                    course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    block_id BIGINT,
                    document_id BIGINT,
                    input_text TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            # A teacher's own chat-window roles, kept across courses.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS instruction_templates (
                    id BIGSERIAL PRIMARY KEY,
                    owner_username TEXT NOT NULL,
                    name TEXT NOT NULL,
                    instructions TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_instruction_templates_owner ON instruction_templates(owner_username);"
            )
            # A line the teacher writes to tell their roles apart in the gallery.
            cur.execute(
                "ALTER TABLE instruction_templates ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';"
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_supervision_notes_course
                ON supervision_notes(course_id, kind, created_at DESC);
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
            # The parts of the students' system prompt the teacher has
            # switched off, and what the prompt stood on when they locked it
            # (a signature; main._prompt_lock_signature).
            for column, ddl in (
                ("parts_off", "ALTER TABLE course_prompts ADD COLUMN parts_off TEXT NOT NULL DEFAULT '';"),
                ("approved_prompt", "ALTER TABLE course_prompts ADD COLUMN approved_prompt TEXT;"),
            ):
                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name = 'course_prompts' AND column_name = %s
                    );
                    """,
                    (column,),
                )
                if not cur.fetchone()[0]:
                    cur.execute(ddl)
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
            # Opening hours for the window. NULL means always open -- the
            # default, so every existing window keeps behaving as before.
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'bot_instances' AND column_name = 'opening_hours'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE bot_instances ADD COLUMN opening_hours JSONB;")
            # The window's password, encrypted with the server's secret key, so
            # the teacher can look it up again. password_hash is what a login
            # is checked against; this is only ever shown to the owner. NULL
            # for windows published before 2026-11-30, whose password was kept
            # as a hash only and cannot be recovered.
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'bot_instances' AND column_name = 'password_encrypted'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE bot_instances ADD COLUMN password_encrypted TEXT;")
            # The teacher's own description of the session -- typically pasted
            # from Moodle, and typically true of that one session only.
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'course_blocks' AND column_name = 'description'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE course_blocks ADD COLUMN description TEXT;")
            # A kursusgang's plan as pasted from Moodle: who teaches it, and
            # the texts it asks for, each found among the uploads or not yet.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS block_plans (
                    block_id BIGINT PRIMARY KEY REFERENCES course_blocks(id) ON DELETE CASCADE,
                    teachers JSONB NOT NULL DEFAULT '[]'::jsonb,
                    imported_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS block_plan_items (
                    id BIGSERIAL PRIMARY KEY,
                    block_id BIGINT NOT NULL REFERENCES course_blocks(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL DEFAULT 0,
                    label TEXT NOT NULL,
                    role TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    url TEXT,
                    ext TEXT,
                    covers JSONB NOT NULL DEFAULT '[]'::jsonb,
                    document_id BIGINT REFERENCES documents(id) ON DELETE SET NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_block_plan_items_block ON block_plan_items(block_id, position);"
            )
            # Slides are the teacher's own frame for the teaching, not
            # literature: the model is told so, and a new chat window leaves
            # them out unless the teacher puts them in. Texts read before the
            # flag are marked once, from their names and the Moodle plan.
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'documents' AND column_name = 'is_slides'
                );
                """
            )
            if not cur.fetchone()[0]:
                cur.execute("ALTER TABLE documents ADD COLUMN is_slides BOOLEAN NOT NULL DEFAULT FALSE;")
                cur.execute(
                    """
                    UPDATE documents SET is_slides = TRUE
                    WHERE kind <> 'draft'
                      AND (lower(filename) LIKE '%%.pptx'
                           OR (COALESCE(display_name, '') || ' ' || filename) ~* %s
                           OR id IN (SELECT document_id FROM block_plan_items
                                     WHERE role = 'slides' AND document_id IS NOT NULL));
                    """,
                    (SLIDES_NAME_SQL,),
                )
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
            # Each teacher's own model. The single row above used to hold the
            # choice for the whole platform, so one teacher switching to a
            # hosted model switched everyone.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_llm_settings (
                    username TEXT PRIMARY KEY,
                    provider TEXT NOT NULL DEFAULT 'ollama',
                    chat_model TEXT,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            # Whoever made the last platform-wide choice keeps it as their own.
            cur.execute(
                """
                INSERT INTO user_llm_settings (username, provider, chat_model)
                SELECT updated_by, provider, chat_model FROM llm_settings
                WHERE id = 1 AND updated_by IS NOT NULL
                ON CONFLICT (username) DO NOTHING;
                """
            )
            # OpenRouter was taken out of RUCAI on 2026-10-23. Its shared key
            # is deleted, and a teacher who had chosen it gets the server's
            # default, as one who has chosen nothing does.
            cur.execute(
                "UPDATE llm_settings SET api_key_encrypted = NULL, api_key_hint = NULL, provider = 'ollama' "
                "WHERE api_key_encrypted IS NOT NULL OR api_key_hint IS NOT NULL OR provider = 'openrouter';"
            )
            cur.execute(
                "UPDATE user_llm_settings SET provider = 'ollama', chat_model = NULL, updated_at = NOW() "
                "WHERE provider = 'openrouter';"
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_exercises_course_id
                ON exercises(course_id);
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
            cur.execute("ALTER TABLE student_chat_messages ADD COLUMN IF NOT EXISTS answer_data JSONB;")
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
            # The bots a window offers its students. A window published with
            # one role shows its name; with several, the students choose. A
            # window without rows is the plain course chat it always was.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS instance_roles (
                    id BIGSERIAL PRIMARY KEY,
                    instance_id BIGINT NOT NULL REFERENCES bot_instances(id) ON DELETE CASCADE,
                    position INT NOT NULL DEFAULT 0,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    editable_instructions_snapshot TEXT NOT NULL,
                    effective_system_prompt_snapshot TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_instance_roles_instance ON instance_roles(instance_id, position);"
            )
            # A conversation keeps the bot it was started with.
            cur.execute(
                """
                ALTER TABLE student_chat_conversations ADD COLUMN IF NOT EXISTS role_id BIGINT
                REFERENCES instance_roles(id) ON DELETE SET NULL;
                """
            )
            # Whose conversation it is: a hash of the key in the student's
            # browser. Everyone in a window shares its login, so without it
            # every student could read every other student's conversations
            # and drafts. Conversations from before have none and are shown
            # to no student.
            cur.execute("ALTER TABLE student_chat_conversations ADD COLUMN IF NOT EXISTS owner_key TEXT;")
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_student_chat_conversations_owner "
                "ON student_chat_conversations(instance_id, owner_key);"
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
                "ALTER TABLE bot_instance_chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector "
                "GENERATED ALWAYS AS (to_tsvector('simple', coalesce(content, ''))) STORED;"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_bot_instance_chunks_content_fts_col ON bot_instance_chunks USING GIN (content_tsv);"
            )
            # Roles are no longer rewritten here. This used to re-mark every chunk
            # containing the word "litteratur" as a reference list on each start,
            # which hid most of some set texts from the model and would undo any
            # reclassification. Roles are set at ingestion (app/content_roles.py)
            # and existing data is reclassified with tools/reclassify_chunks.py.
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

            # "Rød tråd" (beta): one analysis per course. The setup is what the
            # teacher approved -- learning goals, exam form, which sessions
            # count -- and the result is the last analysis run on it.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS redthread_analyses (
                    course_id BIGINT PRIMARY KEY REFERENCES courses(id) ON DELETE CASCADE,
                    setup JSONB,
                    status TEXT NOT NULL DEFAULT 'none',
                    progress JSONB,
                    result JSONB,
                    error TEXT,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            _ensure_sharing_schema(cur)
        conn.commit()


def _ensure_sharing_schema(cur) -> None:
    """Shared teaching courses: an owner and the co-teachers they invited.

    The owner stays in courses.owner_username; course_members holds only the
    co-teachers. Each co-teacher has their own 'active course', kept on their
    membership row -- courses.is_active is the owner's alone.
    """
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS course_members (
            course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
            username TEXT NOT NULL,
            invited_by TEXT NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT FALSE,
            joined_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (course_id, username)
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_course_members_username ON course_members(username);")
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_course_members_one_active
        ON course_members(username) WHERE is_active = TRUE;
        """
    )
    # An invitation is a link the owner sends to a colleague. Only a hash of
    # its token is kept, so the table cannot be read back into working links.
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS course_invitations (
            id BIGSERIAL PRIMARY KEY,
            course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
            token_hash TEXT NOT NULL UNIQUE,
            created_by TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            expires_at TIMESTAMPTZ NOT NULL,
            accepted_by TEXT,
            accepted_at TIMESTAMPTZ,
            revoked_at TIMESTAMPTZ
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_course_invitations_course ON course_invitations(course_id);")
    # A teacher's own conversations with RUCAI stay theirs on a shared course.
    # Until now they belonged to the course, which had one teacher: give the
    # existing ones to that teacher.
    for table in ("chat_conversations", "sparring_conversations"):
        cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS owner_username TEXT;")
        cur.execute(
            f"""
            UPDATE {table} x SET owner_username = c.owner_username
            FROM courses c
            WHERE c.id = x.course_id AND x.owner_username IS NULL;
            """
        )
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{table}_owner ON {table}(course_id, owner_username);"
        )
    # Opslagstavlen: the teachers' notice board on a course, in channels.
    # Kept apart from everything RUCAI reads when it answers: no post ever
    # becomes a chunk, so the AI cannot quote it to a student.
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS board_channels (
            id BIGSERIAL PRIMARY KEY,
            course_id BIGINT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            is_general BOOLEAN NOT NULL DEFAULT FALSE,
            block_id BIGINT REFERENCES course_blocks(id) ON DELETE SET NULL,
            created_by TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """
    )
    cur.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_board_channels_name ON board_channels(course_id, lower(name));"
    )
    cur.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_board_channels_general ON board_channels(course_id) WHERE is_general;"
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS board_posts (
            id BIGSERIAL PRIMARY KEY,
            channel_id BIGINT NOT NULL REFERENCES board_channels(id) ON DELETE CASCADE,
            author TEXT NOT NULL,
            body TEXT NOT NULL,
            pinned BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            edited_at TIMESTAMPTZ
        );
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_board_posts_channel ON board_posts(channel_id, id);")
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS board_reads (
            username TEXT NOT NULL,
            channel_id BIGINT NOT NULL REFERENCES board_channels(id) ON DELETE CASCADE,
            last_read_post_id BIGINT NOT NULL DEFAULT 0,
            PRIMARY KEY (username, channel_id)
        );
        """
    )


# The courses a teacher may open: their own, and those they have joined.
# Takes the username as the named parameter %(u)s.
ACCESSIBLE_COURSES_SQL = (
    "(SELECT id FROM courses WHERE owner_username = %(u)s AND workspace_type <> 'library'"
    " UNION SELECT course_id FROM course_members WHERE username = %(u)s)"
)

_COURSE_COLUMNS = (
    "c.id, c.owner_username, c.title, c.description, c.is_active, c.is_locked, c.created_at,"
    " c.workspace_type, c.term_year, c.term_season"
)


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
        _clear_active_course(cur, owner_username)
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
    return {**_course_row_to_dict(row), "role": "owner"}


def _clear_active_course(cur, username: str) -> None:
    """A teacher has one active course, whether it is their own or shared."""
    cur.execute(
        "UPDATE courses SET is_active = FALSE WHERE is_active = TRUE AND owner_username = %s;",
        (username,),
    )
    cur.execute(
        "UPDATE course_members SET is_active = FALSE WHERE is_active = TRUE AND username = %s;",
        (username,),
    )


def get_active_course(conn: psycopg.Connection, owner_username: str) -> Optional[dict[str, Any]]:
    """The course the teacher has open: one of their own, or one they joined.

    'role' says which: 'owner' or 'teacher' (a co-teacher).
    """
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT {_COURSE_COLUMNS}, 'owner' AS role, 0 AS pref
            FROM courses c
            WHERE c.is_active = TRUE AND c.owner_username = %(u)s
            UNION ALL
            SELECT c.id, c.owner_username, c.title, c.description, TRUE, c.is_locked, c.created_at,
                   c.workspace_type, c.term_year, c.term_season, 'teacher', 1
            FROM courses c
            JOIN course_members m ON m.course_id = c.id
            WHERE m.username = %(u)s AND m.is_active = TRUE
            ORDER BY pref
            LIMIT 1;
            """,
            {"u": owner_username},
        )
        row = cur.fetchone()
    return {**_course_row_to_dict(row[:10]), "role": row[10]} if row else None


def list_courses(conn: psycopg.Connection, owner_username: str) -> list[dict[str, Any]]:
    """The teacher's own courses and the ones they have joined."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT c.id, c.owner_username, c.title, c.description,
                   CASE WHEN c.owner_username = %(u)s THEN c.is_active ELSE COALESCE(m.is_active, FALSE) END,
                   c.is_locked, c.created_at, c.workspace_type, c.term_year, c.term_season,
                   (SELECT count(*) FROM documents d WHERE d.course_id = c.id AND d.kind = 'material'),
                   (SELECT count(*) FROM bot_instances b WHERE b.source_course_id = c.id AND b.is_active),
                   (SELECT count(DISTINCT sc.owner_key)
                      FROM student_chat_conversations sc
                      JOIN bot_instances b ON b.id = sc.instance_id
                     WHERE b.source_course_id = c.id AND sc.owner_key IS NOT NULL),
                   CASE WHEN c.owner_username = %(u)s THEN 'owner' ELSE 'teacher' END,
                   (SELECT count(*) FROM course_members cm WHERE cm.course_id = c.id)
            FROM courses c
            LEFT JOIN course_members m ON m.course_id = c.id AND m.username = %(u)s
            WHERE c.id IN {ACCESSIBLE_COURSES_SQL}
              AND c.workspace_type <> 'library'
            ORDER BY c.term_year DESC NULLS LAST,
                     CASE c.term_season WHEN 'autumn' THEN 2 WHEN 'spring' THEN 1 ELSE 0 END DESC,
                     c.created_at DESC;
            """,
            {"u": owner_username},
        )
        rows = cur.fetchall()
    # What the overview table says about each course: its texts, the chat
    # windows open to students, and how many students have used them.
    # Students have no accounts, so a student is a browser (owner_key);
    # conversations from before owner_key existed are not counted.
    return [
        {
            **_course_row_to_dict(row[:10]),
            "text_count": int(row[10]),
            "window_count": int(row[11]),
            "student_count": int(row[12]),
            "role": row[13],
            # Co-teachers besides the owner; above zero, the course is shared.
            "member_count": int(row[14]),
        }
        for row in rows
    ]


def course_access_role(conn: psycopg.Connection, course_id: int, username: str) -> Optional[str]:
    """'owner', 'teacher' (a co-teacher) or None: may this teacher open the course?"""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT 'owner' FROM courses
            WHERE id = %(c)s AND owner_username = %(u)s AND workspace_type <> 'library'
            UNION ALL
            SELECT 'teacher' FROM course_members WHERE course_id = %(c)s AND username = %(u)s
            LIMIT 1;
            """,
            {"u": username, "c": course_id},
        )
        row = cur.fetchone()
    return row[0] if row else None


def update_course_info(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
    title: str,
    description: Optional[str],
) -> Optional[dict[str, Any]]:
    """Edit a course in place. The owner and co-teachers may; access is part of the WHERE."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            UPDATE courses
            SET title = %(t)s, description = %(d)s
            WHERE id = %(c)s AND id IN {ACCESSIBLE_COURSES_SQL}
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                      term_year, term_season;
            """,
            {"t": title, "d": description, "c": course_id, "u": owner_username},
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
    *,
    title: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Set the title, semester and kind of a course. Access is part of the WHERE.

    Only teaching courses are shared, so a shared course keeps its kind.
    """
    with conn.cursor() as cur:
        cur.execute(
            f"""
            UPDATE courses
            SET term_year = %(y)s,
                term_season = %(s)s,
                workspace_type = CASE
                    WHEN EXISTS (SELECT 1 FROM course_members m WHERE m.course_id = courses.id)
                    THEN workspace_type
                    ELSE COALESCE(%(w)s, workspace_type) END,
                title = COALESCE(%(t)s, title)
            WHERE id = %(c)s AND id IN {ACCESSIBLE_COURSES_SQL}
            RETURNING id, owner_username, title, description, is_active, is_locked, created_at, workspace_type,
                      term_year, term_season;
            """,
            {"y": term_year, "s": term_season, "w": workspace_type, "t": title, "c": course_id, "u": owner_username},
        )
        row = cur.fetchone()
    return _course_row_to_dict(row) if row else None


def set_active_course_by_id(
    conn: psycopg.Connection,
    owner_username: str,
    course_id: int,
) -> Optional[dict[str, Any]]:
    """Open one of the teacher's courses, their own or a shared one."""
    # The teacher's own library is a place for texts, not a course to open;
    # course_access_role never names it.
    role = course_access_role(conn, course_id, owner_username)
    if role is None:
        return None
    with conn.cursor() as cur:
        _clear_active_course(cur, owner_username)
        if role == "owner":
            cur.execute(
                "UPDATE courses SET is_active = TRUE WHERE id = %s AND owner_username = %s;",
                (course_id, owner_username),
            )
        else:
            cur.execute(
                "UPDATE course_members SET is_active = TRUE WHERE course_id = %s AND username = %s;",
                (course_id, owner_username),
            )
    return get_active_course(conn, owner_username)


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


def personal_library_id(conn: psycopg.Connection, owner_username: str) -> int:
    """The teacher's own library: a course that is never listed or opened,
    holding texts brought in for the library rather than for a course --
    from Zotero, so far. Made the first time it is needed."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM courses WHERE owner_username = %s AND workspace_type = 'library' ORDER BY id LIMIT 1;",
            (owner_username,),
        )
        row = cur.fetchone()
        if row:
            return int(row[0])
        cur.execute(
            """
            INSERT INTO courses (owner_username, title, description, is_active, workspace_type)
            VALUES (%s, 'Mit bibliotek', NULL, FALSE, 'library')
            RETURNING id;
            """,
            (owner_username,),
        )
        return int(cur.fetchone()[0])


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


# --- Shared courses ---------------------------------------------------------

INVITATION_DAYS = 7


def _invitation_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def list_course_members(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    """The owner first, then the co-teachers in the order they joined."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT owner_username, 'owner', created_at FROM courses WHERE id = %(c)s
            UNION ALL
            SELECT username, 'teacher', joined_at FROM (
                SELECT username, joined_at FROM course_members WHERE course_id = %(c)s ORDER BY joined_at
            ) m;
            """,
            {"c": course_id},
        )
        rows = cur.fetchall()
    return [
        {
            "username": r[0],
            "role": r[1],
            "joined_at": r[2].isoformat() if isinstance(r[2], datetime) else r[2],
        }
        for r in rows
    ]


def create_course_invitation(conn: psycopg.Connection, course_id: int, created_by: str) -> dict[str, Any]:
    """A single-use link for one colleague. The token is returned once, here."""
    token = token_urlsafe(24)
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO course_invitations (course_id, token_hash, created_by, expires_at)
            VALUES (%s, %s, %s, NOW() + make_interval(days => %s))
            RETURNING id, created_at, expires_at;
            """,
            (course_id, _invitation_hash(token), created_by, INVITATION_DAYS),
        )
        row = cur.fetchone()
    return {
        "id": row[0],
        "token": token,
        "created_at": row[1].isoformat() if isinstance(row[1], datetime) else row[1],
        "expires_at": row[2].isoformat() if isinstance(row[2], datetime) else row[2],
    }


def list_open_invitations(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    """Links sent out and not yet used, withdrawn or expired."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, created_by, created_at, expires_at FROM course_invitations
            WHERE course_id = %s AND accepted_at IS NULL AND revoked_at IS NULL AND expires_at > NOW()
            ORDER BY created_at DESC;
            """,
            (course_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "created_by": r[1],
            "created_at": r[2].isoformat() if isinstance(r[2], datetime) else r[2],
            "expires_at": r[3].isoformat() if isinstance(r[3], datetime) else r[3],
        }
        for r in rows
    ]


def revoke_course_invitation(conn: psycopg.Connection, course_id: int, invitation_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE course_invitations SET revoked_at = NOW()
            WHERE id = %s AND course_id = %s AND accepted_at IS NULL AND revoked_at IS NULL;
            """,
            (invitation_id, course_id),
        )
        return cur.rowcount > 0


def _invitation_state(row: Optional[tuple], username: str, is_member: bool) -> str:
    if row is None:
        return "not_found"
    _id, _course_id, owner, accepted_at, revoked_at, expired, _title = row
    if revoked_at is not None:
        return "revoked"
    if accepted_at is not None:
        return "used"
    if expired:
        return "expired"
    if owner == username:
        return "own_course"
    if is_member:
        return "already_member"
    return "valid"


def _find_invitation(cur, token: str, *, lock: bool = False) -> Optional[tuple]:
    cur.execute(
        f"""
        SELECT i.id, i.course_id, c.owner_username, i.accepted_at, i.revoked_at,
               i.expires_at <= NOW(), c.title
        FROM course_invitations i
        JOIN courses c ON c.id = i.course_id
        WHERE i.token_hash = %s
        {"FOR UPDATE OF i" if lock else ""};
        """,
        (_invitation_hash(token),),
    )
    return cur.fetchone()


def _is_member(cur, course_id: int, username: str) -> bool:
    cur.execute(
        "SELECT 1 FROM course_members WHERE course_id = %s AND username = %s;",
        (course_id, username),
    )
    return cur.fetchone() is not None


def preview_course_invitation(conn: psycopg.Connection, token: str, username: str) -> dict[str, Any]:
    """What the invited teacher sees before accepting: the course and its owner.

    Nothing about the course is told for a link that does not work.
    """
    with conn.cursor() as cur:
        row = _find_invitation(cur, token)
        state = _invitation_state(row, username, bool(row) and _is_member(cur, row[1], username))
    if state not in ("valid", "already_member", "own_course"):
        return {"state": state}
    return {"state": state, "course_id": row[1], "course_title": row[6], "owner_username": row[2]}


def accept_course_invitation(conn: psycopg.Connection, token: str, username: str) -> dict[str, Any]:
    """Join the course the link is for. The link is used up by the first teacher."""
    with conn.cursor() as cur:
        row = _find_invitation(cur, token, lock=True)
        state = _invitation_state(row, username, bool(row) and _is_member(cur, row[1], username))
        if state != "valid":
            return {"state": state, **({"course_id": row[1]} if state in ("already_member", "own_course") else {})}
        invitation_id, course_id, owner = row[0], row[1], row[2]
        cur.execute(
            "INSERT INTO course_members (course_id, username, invited_by) VALUES (%s, %s, %s);",
            (course_id, username, owner),
        )
        cur.execute(
            "UPDATE course_invitations SET accepted_by = %s, accepted_at = NOW() WHERE id = %s;",
            (username, invitation_id),
        )
    return {"state": "joined", "course_id": course_id}


def _drop_private_conversations(cur, course_id: int, username: str) -> None:
    """A teacher who leaves takes nothing with them and leaves nothing private behind."""
    for table in ("chat_conversations", "sparring_conversations"):
        cur.execute(
            f"DELETE FROM {table} WHERE course_id = %s AND owner_username = %s;",
            (course_id, username),
        )


def remove_course_member(conn: psycopg.Connection, course_id: int, username: str) -> bool:
    """Take a co-teacher off the course, or let them leave it.

    The windows and texts they added stay: they belong to the course. Their
    own conversations with RUCAI about it go.
    """
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM course_members WHERE course_id = %s AND username = %s;",
            (course_id, username),
        )
        if cur.rowcount == 0:
            return False
        _drop_private_conversations(cur, course_id, username)
    return True


def transfer_course_ownership(conn: psycopg.Connection, course_id: int, owner: str, new_owner: str) -> bool:
    """Hand a course to one of its co-teachers. The old owner stays on as a co-teacher."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT is_active FROM courses WHERE id = %s AND owner_username = %s FOR UPDATE;",
            (course_id, owner),
        )
        course = cur.fetchone()
        if course is None:
            return False
        cur.execute(
            "DELETE FROM course_members WHERE course_id = %s AND username = %s RETURNING is_active;",
            (course_id, new_owner),
        )
        member = cur.fetchone()
        if member is None:
            return False
        # Each keeps the course open if they had it open. Clear first: both
        # partial unique indexes allow one active course per teacher.
        cur.execute("UPDATE courses SET is_active = FALSE WHERE id = %s;", (course_id,))
        if member[0]:
            _clear_active_course(cur, new_owner)
        cur.execute(
            "UPDATE courses SET owner_username = %s, is_active = %s WHERE id = %s;",
            (new_owner, bool(member[0]), course_id),
        )
        cur.execute(
            """
            INSERT INTO course_members (course_id, username, invited_by, is_active)
            VALUES (%s, %s, %s, %s);
            """,
            (course_id, owner, new_owner, bool(course[0])),
        )
    return True


def shared_courses_owned(conn: psycopg.Connection, username: str) -> list[dict[str, Any]]:
    """The teacher's own courses that colleagues have joined."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, count(m.username)
            FROM courses c JOIN course_members m ON m.course_id = c.id
            WHERE c.owner_username = %s
            GROUP BY c.id, c.title
            ORDER BY c.title;
            """,
            (username,),
        )
        return [{"id": r[0], "title": r[1], "member_count": int(r[2])} for r in cur.fetchall()]


def get_or_create_document(
    conn: psycopg.Connection,
    course_id: int,
    path: str,
    filename: str,
    source: Optional[str],
    kind: Optional[str] = None,
) -> int:
    # kind=None keeps what a re-read document already was: re-ingesting a
    # draft must not quietly turn it into literature. Whether it is slides is
    # guessed once, when the text is new; after that it is the teacher's call.
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (course_id, path, filename, source, kind, is_slides)
            VALUES (%s, %s, %s, %s, COALESCE(%s, 'material'), %s)
            ON CONFLICT (path) DO UPDATE
            SET course_id = EXCLUDED.course_id,
                filename = EXCLUDED.filename,
                source = EXCLUDED.source,
                kind = COALESCE(%s, documents.kind)
            RETURNING id;
            """,
            (course_id, path, filename, source, kind, kind != "draft" and looks_like_slides(filename), kind),
        )
        doc_id = cur.fetchone()[0]
    return doc_id


def get_document_kind(conn: psycopg.Connection, document_id: int) -> str:
    with conn.cursor() as cur:
        cur.execute("SELECT kind FROM documents WHERE id = %s;", (document_id,))
        row = cur.fetchone()
    return str(row[0]) if row and row[0] else "material"


def set_document_kind(conn: psycopg.Connection, document_id: int, kind: str) -> None:
    """Move a document between literature and drafts, passages included.

    To a draft, every passage becomes 'draft' and drops out of all searches.
    Back to literature, each passage is classified afresh, the same way a new
    upload would be.
    """
    from .content_roles import classify_chunk_role

    with conn.cursor() as cur:
        cur.execute("UPDATE documents SET kind = %s WHERE id = %s;", (kind, document_id))
        if kind == "draft":
            cur.execute("UPDATE chunks SET chunk_role = 'draft' WHERE document_id = %s;", (document_id,))
            return
        cur.execute("SELECT id, content FROM chunks WHERE document_id = %s;", (document_id,))
        for chunk_id, content in cur.fetchall():
            cur.execute(
                "UPDATE chunks SET chunk_role = %s WHERE id = %s;",
                (classify_chunk_role(content or ""), chunk_id),
            )


def library_documents(conn: psycopg.Connection, owner_username: str) -> list[dict[str, Any]]:
    """Every readable text a teacher has in their own courses -- not the
    shared PPL literature, and never a group's draft."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.id, d.course_id, c.title, COALESCE(c.workspace_type, 'teaching'), d.filename,
                   COALESCE(d.display_name, ''), d.path,
                   d.created_at, d.file_sha256, COALESCE(d.ref_title, ''), COALESCE(d.ref_authors, ''),
                   COALESCE(d.ref_year, ''), COALESCE(d.ref_source, ''), COALESCE(d.zotero_key, ''),
                   (SELECT COUNT(*) FROM chunks ch WHERE ch.document_id = d.id) AS chunk_count
            FROM documents d
            JOIN courses c ON c.id = d.course_id
            WHERE c.owner_username = %s
              AND NOT COALESCE(c.is_library, FALSE)
              AND COALESCE(d.kind, 'material') <> 'draft'
            ORDER BY d.created_at;
            """,
            (owner_username,),
        )
        keys = ("id", "course_id", "course_title", "course_kind", "filename", "display_name", "path", "created_at",
                "file_sha256", "ref_title", "ref_authors", "ref_year", "ref_source", "zotero_key", "chunk_count")
        return [dict(zip(keys, r)) for r in cur.fetchall()]


def set_document_sha(conn: psycopg.Connection, document_id: int, sha256: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE documents SET file_sha256 = %s WHERE id = %s;", (sha256, document_id))


def set_document_reference(
    conn: psycopg.Connection, document_ids: list[int], title: str, authors: str, year: str, source: str
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents SET ref_title = %s, ref_authors = %s, ref_year = %s, ref_source = %s
            WHERE id = ANY(%s);
            """,
            (title, authors, year, source, list(document_ids)),
        )


def set_document_zotero_key(conn: psycopg.Connection, document_id: int, zotero_key: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE documents SET zotero_key = %s WHERE id = %s;", (zotero_key, document_id))


def get_zotero_account(conn: psycopg.Connection, username: str) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT zotero_user_id, COALESCE(zotero_username, ''), api_key_encrypted, COALESCE(api_key_hint, '')
            FROM zotero_accounts WHERE username = %s;
            """,
            (username,),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {"user_id": row[0], "username": row[1], "api_key_encrypted": row[2], "api_key_hint": row[3]}


def save_zotero_account(
    conn: psycopg.Connection, username: str, user_id: str, zotero_username: str, api_key_encrypted: str, hint: str
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO zotero_accounts (username, zotero_user_id, zotero_username, api_key_encrypted, api_key_hint, updated_at)
            VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (username) DO UPDATE SET
                zotero_user_id = EXCLUDED.zotero_user_id,
                zotero_username = EXCLUDED.zotero_username,
                api_key_encrypted = EXCLUDED.api_key_encrypted,
                api_key_hint = EXCLUDED.api_key_hint,
                updated_at = NOW();
            """,
            (username, user_id, zotero_username, api_key_encrypted, hint),
        )


def delete_zotero_account(conn: psycopg.Connection, username: str) -> None:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM zotero_accounts WHERE username = %s;", (username,))


def _copy_columns(cur, table: str, skip: set[str]) -> list[str]:
    cur.execute(
        """
        SELECT column_name FROM information_schema.columns
        WHERE table_name = %s AND is_generated = 'NEVER'
        ORDER BY ordinal_position;
        """,
        (table,),
    )
    return [r[0] for r in cur.fetchall() if r[0] not in skip]


def copy_document_to_course(
    conn: psycopg.Connection, document_id: int, target_course_id: int, new_path: str
) -> int:
    """A text already read, put into another course as it is: the document and
    every passage with its embedding, so nothing is read or embedded again.
    The copy is the course's own -- deleting it elsewhere does not touch it."""
    with conn.cursor() as cur:
        doc_cols = _copy_columns(cur, "documents", {"id", "course_id", "path", "created_at", "applies_to_all_blocks"})
        cols = ", ".join(doc_cols)
        cur.execute(
            f"""
            INSERT INTO documents (course_id, path, {cols})
            SELECT %s, %s, {cols} FROM documents WHERE id = %s
            RETURNING id;
            """,
            (target_course_id, new_path, document_id),
        )
        new_id = int(cur.fetchone()[0])
        chunk_cols = ", ".join(_copy_columns(cur, "chunks", {"id", "document_id", "created_at"}))
        cur.execute(
            f"""
            INSERT INTO chunks (document_id, {chunk_cols})
            SELECT %s, {chunk_cols} FROM chunks WHERE document_id = %s ORDER BY chunk_index;
            """,
            (new_id, document_id),
        )
    return new_id


def first_passages(conn: psycopg.Connection, document_id: int, limit: int = 4) -> list[str]:
    """The opening of a text -- title page included -- for guessing its reference."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT content FROM chunks
            WHERE document_id = %s AND chunk_role IN ('front_matter', 'content')
            ORDER BY chunk_index LIMIT %s;
            """,
            (document_id, limit),
        )
        return [str(r[0] or "") for r in cur.fetchall()]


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
                   d.suggested_questions,
                   d.ingest_report,
                   d.kind,
                   d.is_slides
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
            "ingest_report": _decode_report(row[10]),
            "kind": row[11] or "material",
            "is_slides": bool(row[12]),
        }
        for row in rows
    ]


def _decode_report(raw: object) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def set_document_ingest_report(
    conn: psycopg.Connection,
    document_id: int,
    report: dict[str, Any],
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE documents SET ingest_report = %s WHERE id = %s;",
            (json.dumps(report), document_id),
        )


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


def get_course_prompt_settings(conn: psycopg.Connection, course_id: int) -> dict[str, object]:
    """The parts switched off in the students' system prompt, and the
    signature of the prompt the teacher locked (None: not locked)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT parts_off, approved_prompt FROM course_prompts WHERE course_id = %s LIMIT 1;",
            (course_id,),
        )
        row = cur.fetchone()
    if not row:
        return {"parts_off": [], "approved_prompt": None}
    return {"parts_off": [p for p in str(row[0] or "").split(",") if p], "approved_prompt": row[1]}


def set_course_prompt_settings(
    conn: psycopg.Connection,
    course_id: int,
    parts_off: Optional[list[str]] = None,
    approved_prompt: Optional[str] = None,
    set_approved: bool = False,
) -> None:
    """Changes what is given; a course with no saved instructions gets a row
    with none, which reads as the default instructions."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO course_prompts (course_id, editable_instructions)
            VALUES (%s, '')
            ON CONFLICT (course_id) DO NOTHING;
            """,
            (course_id,),
        )
        if parts_off is not None:
            cur.execute(
                "UPDATE course_prompts SET parts_off = %s, updated_at = NOW() WHERE course_id = %s;",
                (",".join(parts_off), course_id),
            )
        if set_approved:
            cur.execute(
                "UPDATE course_prompts SET approved_prompt = %s, updated_at = NOW() WHERE course_id = %s;",
                (approved_prompt, course_id),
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
    kind: Optional[str] = None,
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO ingest_jobs (course_id, path, scan_mode, status, progress, kind)
            VALUES (%s, %s, %s, 'queued', 0, %s)
            RETURNING id;
            """,
            (course_id, path, scan_mode, kind),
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


def count_pending_ingest_jobs(conn: psycopg.Connection, owner_username: str) -> int:
    """Texts on their way into a teacher's courses or library: queued or
    being read, not yet a document. A group's draft is not one."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*) FROM ingest_jobs j
            JOIN courses c ON c.id = j.course_id
            WHERE c.owner_username = %s
              AND NOT COALESCE(c.is_library, FALSE)
              AND j.status IN ('queued', 'running')
              AND j.document_id IS NULL
              AND COALESCE(j.kind, 'material') <> 'draft'
              -- Reading a text in again is not a new text.
              AND NOT EXISTS (SELECT 1 FROM documents d WHERE d.path = j.path)
              -- A job left behind by a restart never finishes; it must not
              -- hold a place for ever.
              AND j.updated_at > NOW() - INTERVAL '6 hours';
            """,
            (owner_username,),
        )
        return int(cur.fetchone()[0])


INTERRUPTED_JOB_ERROR = "Afbrudt, fordi RUCAI blev genstartet. Hent filen igen eller læg den op igen."


def fail_interrupted_ingest_jobs(conn: psycopg.Connection) -> int:
    """Jobs left queued or running when RUCAI stopped. Reading in runs in the
    server's own threads, so at start-up no job can still be going; without
    this they would say "i kø" for ever."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE ingest_jobs SET status = 'failed', progress = 100, error = %s, updated_at = NOW()
            WHERE status IN ('queued', 'running') AND document_id IS NULL;
            """,
            (INTERRUPTED_JOB_ERROR,),
        )
        return cur.rowcount or 0


def get_ingest_job(conn: psycopg.Connection, job_id: int) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT j.id, j.course_id, j.document_id, j.path, j.scan_mode, j.status, j.progress, j.error,
                   j.created_at, j.updated_at, d.language,
                   COALESCE(cnt.chunk_count, 0) AS chunk_count,
                   d.ingest_report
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
        "ingest_report": _decode_report(row[12]),
    }


SPARRING_TITLE_CHARS = 60


def create_sparring_conversation(
    conn: psycopg.Connection, course_id: int, title: str, *, owner_username: str
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO sparring_conversations (course_id, title, owner_username) VALUES (%s, %s, %s) RETURNING id;",
            (course_id, (title or "").strip()[:SPARRING_TITLE_CHARS], owner_username),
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


def list_sparring_conversations(
    conn: psycopg.Connection, course_id: int, *, owner_username: str
) -> list[dict[str, Any]]:
    """The teacher's own conversations on the course; a co-teacher's are not shown."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.updated_at, COUNT(m.id)
            FROM sparring_conversations c
            LEFT JOIN sparring_messages m ON m.conversation_id = c.id
            WHERE c.course_id = %s AND c.owner_username = %s
            GROUP BY c.id
            ORDER BY c.updated_at DESC;
            """,
            (course_id, owner_username),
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
    *,
    owner_username: str,
) -> Optional[list[dict[str, str]]]:
    """None when the conversation is not this course's -- the course scope is
    the authorisation check, so it belongs in the query."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM sparring_conversations WHERE id = %s AND course_id = %s AND owner_username = %s;",
            (conversation_id, course_id, owner_username),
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
    *,
    owner_username: str,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE sparring_conversations SET title = %s WHERE id = %s AND course_id = %s AND owner_username = %s;",
            ((title or "").strip()[:SPARRING_TITLE_CHARS], conversation_id, course_id, owner_username),
        )
        return cur.rowcount > 0


def delete_sparring_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int, *, owner_username: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM sparring_conversations WHERE id = %s AND course_id = %s AND owner_username = %s;",
            (conversation_id, course_id, owner_username),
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
        "sdu_input_tokens": 0,
        "sdu_output_tokens": 0,
        "remote_cost_usd": 0.0,
        "requests": 0,
        "seconds": 0.0,
    }
    for provider, inp, out, cost, count, seconds in rows:
        key = "remote" if provider in ("openrouter", "sdu") else "local"
        totals[f"{key}_tokens"] += int(inp) + int(out)
        if provider == "sdu":
            totals["sdu_input_tokens"] += int(inp)
            totals["sdu_output_tokens"] += int(out)
        if key == "remote":
            totals["remote_cost_usd"] += float(cost)
        totals["requests"] += int(count)
        totals["seconds"] += float(seconds or 0.0)
    return totals


def create_chat_conversation(
    conn: psycopg.Connection, course_id: int, title: str, *, owner_username: str
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO chat_conversations (course_id, title, owner_username) VALUES (%s, %s, %s) RETURNING id;",
            (course_id, (title or "").strip()[:SPARRING_TITLE_CHARS], owner_username),
        )
        return int(cur.fetchone()[0])


def list_chat_conversations(
    conn: psycopg.Connection, course_id: int, *, owner_username: str
) -> list[dict[str, Any]]:
    """The teacher's own conversations on the course; a co-teacher's are not shown."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.updated_at, COUNT(m.id)
            FROM chat_conversations c
            LEFT JOIN chat_messages m ON m.conversation_id = c.id
            WHERE c.course_id = %s AND c.owner_username = %s
            GROUP BY c.id
            ORDER BY c.updated_at DESC;
            """,
            (course_id, owner_username),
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
    conn: psycopg.Connection, course_id: int, conversation_id: int, *, owner_username: str
) -> Optional[list[dict[str, Any]]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM chat_conversations WHERE id = %s AND course_id = %s AND owner_username = %s;",
            (conversation_id, course_id, owner_username),
        )
        if cur.fetchone() is None:
            return None
        cur.execute(
            "SELECT id, role, content, created_at, answer_data FROM chat_messages WHERE conversation_id = %s ORDER BY id;",
            (conversation_id,),
        )
        return [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "created_at": r[3].isoformat() if isinstance(r[3], datetime) else r[3],
                **({"answer_data": r[4]} if r[4] else {}),
            }
            for r in cur.fetchall()
        ]


def rename_chat_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int, title: str, *, owner_username: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE chat_conversations SET title = %s WHERE id = %s AND course_id = %s AND owner_username = %s;",
            ((title or "").strip()[:SPARRING_TITLE_CHARS], conversation_id, course_id, owner_username),
        )
        return cur.rowcount > 0


def delete_chat_conversation(
    conn: psycopg.Connection, course_id: int, conversation_id: int, *, owner_username: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chat_conversations WHERE id = %s AND course_id = %s AND owner_username = %s;",
            (conversation_id, course_id, owner_username),
        )
        return cur.rowcount > 0


def insert_chat_message(
    conn: psycopg.Connection,
    course_id: int,
    role: str,
    content: str,
    conversation_id: Optional[int] = None,
    answer_data: Optional[dict[str, Any]] = None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chat_messages (course_id, role, content, conversation_id, answer_data)
            VALUES (%s, %s, %s, %s, %s::jsonb);
            """,
            (course_id, role, content, conversation_id,
             json.dumps(answer_data, ensure_ascii=False, default=str) if answer_data else None),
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
    *,
    owner_username: str,
) -> list[dict[str, Any]]:
    """The teacher's own messages on the course, across their conversations."""
    capped_limit = max(1, min(limit, 500))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.id, m.role, m.content, m.created_at
            FROM chat_messages m
            JOIN chat_conversations c ON c.id = m.conversation_id
            WHERE m.course_id = %s AND c.owner_username = %s
            ORDER BY m.created_at ASC
            LIMIT %s;
            """,
            (course_id, owner_username, capped_limit),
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


def delete_chat_messages_for_course(conn: psycopg.Connection, course_id: int, *, owner_username: str) -> int:
    """Clear the teacher's own chat on the course; a co-teacher's stays."""
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM chat_messages
            WHERE course_id = %s
              AND conversation_id IN (
                  SELECT id FROM chat_conversations WHERE course_id = %s AND owner_username = %s)
            RETURNING id;
            """,
            (course_id, course_id, owner_username),
        )
        rows = cur.fetchall()
    return len(rows)


def create_student_conversation(
    conn: psycopg.Connection, instance_id: int, title: str, role_id: Optional[int] = None, *, owner_key: str
) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO student_chat_conversations (instance_id, title, role_id, owner_key) "
            "VALUES (%s, %s, %s, %s) RETURNING id;",
            (instance_id, (title or "").strip()[:SPARRING_TITLE_CHARS], role_id, owner_key),
        )
        return int(cur.fetchone()[0])


def get_student_conversation_role(
    conn: psycopg.Connection, instance_id: int, conversation_id: int, *, owner_key: str
) -> Optional[int]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT role_id FROM student_chat_conversations WHERE id = %s AND instance_id = %s AND owner_key = %s;",
            (conversation_id, instance_id, owner_key),
        )
        row = cur.fetchone()
    return int(row[0]) if row and row[0] is not None else None


def create_instance_roles(
    conn: psycopg.Connection, instance_id: int, roles: list[dict[str, str]]
) -> list[dict[str, Any]]:
    created = []
    with conn.cursor() as cur:
        for position, role in enumerate(roles):
            cur.execute(
                """
                INSERT INTO instance_roles (
                    instance_id, position, name, description,
                    editable_instructions_snapshot, effective_system_prompt_snapshot
                ) VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    instance_id,
                    position,
                    role["name"],
                    role.get("description") or "",
                    role["instructions"],
                    role["effective_prompt"],
                ),
            )
            created.append({"id": int(cur.fetchone()[0]), "name": role["name"], "description": role.get("description") or ""})
    return created


def list_instance_roles(conn: psycopg.Connection, instance_id: int) -> list[dict[str, Any]]:
    """The bots a window offers, without their prompts: this goes to students."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, name, description FROM instance_roles WHERE instance_id = %s ORDER BY position, id;",
            (instance_id,),
        )
        return [{"id": int(r[0]), "name": r[1], "description": r[2]} for r in cur.fetchall()]


def role_names_for_owner(conn: psycopg.Connection, owner_username: str) -> dict[int, list[str]]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT r.instance_id, r.name FROM instance_roles r
            JOIN bot_instances i ON i.id = r.instance_id
            WHERE i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            ORDER BY r.instance_id, r.position, r.id;
            """,
            {"u": owner_username},
        )
        names: dict[int, list[str]] = {}
        for instance_id, name in cur.fetchall():
            names.setdefault(int(instance_id), []).append(name)
    return names


def get_instance_role(conn: psycopg.Connection, instance_id: int, role_id: int) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, name, description, effective_system_prompt_snapshot
            FROM instance_roles WHERE id = %s AND instance_id = %s;
            """,
            (role_id, instance_id),
        )
        r = cur.fetchone()
    if not r:
        return None
    return {"id": int(r[0]), "name": r[1], "description": r[2], "effective_system_prompt_snapshot": r[3]}


def list_student_conversations(conn: psycopg.Connection, instance_id: int, *, owner_key: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.title, c.updated_at, COUNT(m.id), c.role_id
            FROM student_chat_conversations c
            LEFT JOIN student_chat_messages m ON m.conversation_id = c.id
            WHERE c.instance_id = %s AND c.owner_key = %s
            GROUP BY c.id
            ORDER BY c.updated_at DESC;
            """,
            (instance_id, owner_key),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "title": r[1],
            "updated_at": r[2].isoformat() if isinstance(r[2], datetime) else r[2],
            "message_count": r[3],
            "role_id": r[4],
        }
        for r in rows
    ]


def get_student_conversation(
    conn: psycopg.Connection, instance_id: int, conversation_id: int, *, owner_key: str
) -> Optional[list[dict[str, Any]]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM student_chat_conversations WHERE id = %s AND instance_id = %s AND owner_key = %s;",
            (conversation_id, instance_id, owner_key),
        )
        if cur.fetchone() is None:
            return None
        cur.execute(
            "SELECT id, role, content, created_at, answer_data FROM student_chat_messages WHERE conversation_id = %s ORDER BY id;",
            (conversation_id,),
        )
        return [
            {
                "id": r[0],
                "role": r[1],
                "content": r[2],
                "created_at": r[3].isoformat() if isinstance(r[3], datetime) else r[3],
                **({"answer_data": r[4]} if r[4] else {}),
            }
            for r in cur.fetchall()
        ]


def rename_student_conversation(
    conn: psycopg.Connection, instance_id: int, conversation_id: int, title: str, *, owner_key: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE student_chat_conversations SET title = %s WHERE id = %s AND instance_id = %s AND owner_key = %s;",
            ((title or "").strip()[:SPARRING_TITLE_CHARS], conversation_id, instance_id, owner_key),
        )
        return cur.rowcount > 0


def delete_student_conversation(
    conn: psycopg.Connection, instance_id: int, conversation_id: int, *, owner_key: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM student_chat_conversations WHERE id = %s AND instance_id = %s AND owner_key = %s;",
            (conversation_id, instance_id, owner_key),
        )
        return cur.rowcount > 0


def insert_student_chat_message(
    conn: psycopg.Connection,
    instance_id: int,
    role: str,
    content: str,
    conversation_id: Optional[int] = None,
    answer_data: Optional[dict[str, Any]] = None,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO student_chat_messages (instance_id, role, content, conversation_id, answer_data)
            VALUES (%s, %s, %s, %s, %s::jsonb);
            """,
            (instance_id, role, content, conversation_id,
             json.dumps(answer_data, ensure_ascii=False, default=str) if answer_data else None),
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
    *,
    owner_key: str,
) -> list[dict[str, Any]]:
    """This student's own messages in the window -- never the class's."""
    capped_limit = max(1, min(limit, 500))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT m.id, m.role, m.content, m.created_at
            FROM student_chat_messages m
            JOIN student_chat_conversations c ON c.id = m.conversation_id
            WHERE m.instance_id = %s AND c.owner_key = %s
            ORDER BY m.created_at ASC
            LIMIT %s;
            """,
            (instance_id, owner_key, capped_limit),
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


def delete_student_chat_messages_for_instance(conn: psycopg.Connection, instance_id: int, *, owner_key: str) -> int:
    """This student's own conversations in the window, with their messages."""
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM student_chat_messages m
            USING student_chat_conversations c
            WHERE m.conversation_id = c.id AND m.instance_id = %s AND c.owner_key = %s
            RETURNING m.id;
            """,
            (instance_id, owner_key),
        )
        rows = cur.fetchall()
        cur.execute(
            "DELETE FROM student_chat_conversations WHERE instance_id = %s AND owner_key = %s;",
            (instance_id, owner_key),
        )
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
    password_encrypted: Optional[str] = None,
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
                effective_system_prompt_snapshot,
                password_encrypted
            )
            VALUES (%s, %s, %s, %s, %s, TRUE, %s, %s, %s, %s)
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
                password_encrypted,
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
    include_slides: bool = False,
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
              AND c.chunk_role <> 'draft'
              AND (%s OR NOT d.is_slides)
            RETURNING id;
            """,
            (instance_id, source_course_id, include_slides),
        )
        rows = cur.fetchall()
    return len(rows)


def list_bot_instances_for_owner(conn: psycopg.Connection, owner_username: str) -> list[dict[str, Any]]:
    """Every window on the courses the teacher may open, whoever published it."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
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
            WHERE i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            ORDER BY i.published_at DESC;
            """,
            {"u": owner_username},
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
    """One window, if it is on a course the teacher may open."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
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
            WHERE i.id = %(i)s
              AND i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            LIMIT 1;
            """,
            {"i": instance_id, "u": owner_username},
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


def get_bot_instance_password(
    conn: psycopg.Connection, instance_id: int, owner_username: str
) -> tuple[bool, Optional[str]]:
    """(the window exists for this owner, its encrypted password or None)."""
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT password_encrypted FROM bot_instances i WHERE id = %(i)s AND i.source_course_id IN {ACCESSIBLE_COURSES_SQL};",
            {"i": instance_id, "u": owner_username},
        )
        row = cur.fetchone()
    if not row:
        return False, None
    return True, row[0]


def set_bot_instance_password(
    conn: psycopg.Connection,
    instance_id: int,
    owner_username: str,
    password_hash: str,
    password_encrypted: str,
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            UPDATE bot_instances i
            SET password_hash = %(h)s, password_encrypted = %(e)s
            WHERE id = %(i)s AND i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            RETURNING id;
            """,
            {"h": password_hash, "e": password_encrypted, "i": instance_id, "u": owner_username},
        )
        return cur.fetchone() is not None


def instance_ids_with_saved_password(conn: psycopg.Connection, owner_username: str) -> set[int]:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id FROM bot_instances i WHERE i.source_course_id IN {ACCESSIBLE_COURSES_SQL} AND password_encrypted IS NOT NULL;",
            {"u": owner_username},
        )
        return {int(r[0]) for r in cur.fetchall()}


def set_bot_instance_status(
    conn: psycopg.Connection,
    instance_id: int,
    owner_username: str,
    is_active: bool,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            UPDATE bot_instances i
            SET is_active = %(a)s
            WHERE id = %(i)s
              AND i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            RETURNING id;
            """,
            {"a": is_active, "i": instance_id, "u": owner_username},
        )
        row = cur.fetchone()
        if not row:
            return None
    return get_bot_instance_for_owner(conn, instance_id, owner_username)


def get_window_course_title(conn: psycopg.Connection, instance_code: str) -> Optional[str]:
    """The course an active window belongs to, for its login page. Only the
    course title: the window's own name is the teacher's internal label."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.title
            FROM bot_instances i
            JOIN courses c ON c.id = i.source_course_id
            WHERE i.instance_code = %s AND i.is_active
            """,
            (instance_code,),
        )
        row = cur.fetchone()
    return str(row[0]) if row and row[0] else None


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
            f"""
            DELETE FROM bot_instances i
            WHERE id = %(i)s
              AND i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            RETURNING id;
            """,
            {"i": instance_id, "u": owner_username},
        )
        row = cur.fetchone()
    return bool(row)


def window_document_ids(conn: psycopg.Connection, instance_id: int) -> dict[int, int]:
    """The course texts a window holds a copy of: document id -> passages.
    Copies from texts deleted since have no document left and are not listed."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT source_document_id, COUNT(*) FROM bot_instance_chunks
            WHERE instance_id = %s AND source_document_id IS NOT NULL
            GROUP BY source_document_id;
            """,
            (instance_id,),
        )
        return {int(r[0]): int(r[1]) for r in cur.fetchall()}


def add_documents_to_instance(
    conn: psycopg.Connection, instance_id: int, source_course_id: int, document_ids: list[int]
) -> int:
    """Copies texts from the window's own course into it, as publishing does:
    each once, and never a group's draft."""
    if not document_ids:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO bot_instance_chunks (
                instance_id, source_document_id, filename, page_start,
                chunk_index, chunk_role, content, embedding
            )
            SELECT %s, d.id, COALESCE(NULLIF(d.display_name, ''), d.filename),
                   c.page_start, c.chunk_index, c.chunk_role, c.content, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.course_id = %s
              AND d.id = ANY(%s)
              AND c.chunk_role <> 'draft'
              AND NOT EXISTS (
                  SELECT 1 FROM bot_instance_chunks b
                  WHERE b.instance_id = %s AND b.source_document_id = d.id
              )
            RETURNING id;
            """,
            (instance_id, source_course_id, list(document_ids), instance_id),
        )
        return len(cur.fetchall())


def remove_documents_from_instance(conn: psycopg.Connection, instance_id: int, document_ids: list[int]) -> int:
    if not document_ids:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM bot_instance_chunks WHERE instance_id = %s AND source_document_id = ANY(%s);",
            (instance_id, list(document_ids)),
        )
        return cur.rowcount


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


def update_exercise_content(
    conn: psycopg.Connection, course_id: int, exercise_id: int, content: str
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE exercises
            SET content = %s
            WHERE id = %s
              AND course_id = %s
            RETURNING id;
            """,
            (content, exercise_id, course_id),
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


def get_llm_settings(conn: psycopg.Connection, username: Optional[str] = None) -> Optional[dict[str, Any]]:
    """The model this user has chosen, with the platform's shared API key.

    A user with no choice of their own gets the default (provider 'ollama',
    no model), which resolves to the model configured on the server.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT api_key_encrypted, api_key_hint FROM llm_settings WHERE id = 1;")
        shared = cur.fetchone()
        own = None
        if username:
            cur.execute(
                "SELECT provider, chat_model, updated_at FROM user_llm_settings WHERE username = %s;",
                (username,),
            )
            own = cur.fetchone()
    if not shared and not own:
        return None
    return {
        "provider": (own[0] if own else None) or "ollama",
        "chat_model": own[1] if own else None,
        "api_key_encrypted": shared[0] if shared else None,
        "api_key_hint": shared[1] if shared else None,
        "updated_by": username if own else None,
        "updated_at": (own[2].isoformat() if own and isinstance(own[2], datetime) else (own[2] if own else None)),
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
    """Save this user's model. The shared key is only overwritten when
    replace_key is True, so changing model keeps the existing key."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO user_llm_settings (username, provider, chat_model, updated_at)
            VALUES (%s, %s, %s, NOW())
            ON CONFLICT (username) DO UPDATE SET
                provider = EXCLUDED.provider,
                chat_model = EXCLUDED.chat_model,
                updated_at = NOW();
            """,
            (updated_by, provider, chat_model),
        )
        if replace_key:
            cur.execute(
                """
                INSERT INTO llm_settings (id, provider, api_key_encrypted, api_key_hint, updated_by, updated_at)
                VALUES (1, 'ollama', %s, %s, %s, NOW())
                ON CONFLICT (id) DO UPDATE SET
                    api_key_encrypted = EXCLUDED.api_key_encrypted,
                    api_key_hint = EXCLUDED.api_key_hint,
                    updated_by = EXCLUDED.updated_by,
                    updated_at = NOW();
                """,
                (api_key_encrypted, api_key_hint, updated_by),
            )
    return get_llm_settings(conn, updated_by) or {}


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


_BLOCK_COLUMNS = "b.id, b.course_id, b.name, b.goal, b.position, b.created_at, b.description"


def _block_row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "id": row[0],
        "course_id": row[1],
        "name": row[2],
        "goal": row[3],
        "position": row[4],
        "created_at": row[5].isoformat() if isinstance(row[5], datetime) else row[5],
        "description": row[6] if len(row) > 6 else None,
    }


def list_blocks_for_course(conn: psycopg.Connection, course_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT b.id, b.course_id, b.name, b.goal, b.position, b.created_at, b.description,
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
        item = _block_row_to_dict(row[:7])
        item["document_ids"] = list(row[7] or [])
        blocks.append(item)
    return blocks


def block_scope_document_ids(
    conn: psycopg.Connection, course_id: int, block_id: int
) -> Optional[list[int]]:
    """The texts a teaching block covers: its own, and those marked as
    running through every block. None when the block is not in the course."""
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM course_blocks WHERE id = %s AND course_id = %s", (block_id, course_id))
        if cur.fetchone() is None:
            return None
        cur.execute(
            """
            SELECT d.id
            FROM documents d
            LEFT JOIN block_documents bd ON bd.document_id = d.id AND bd.block_id = %s
            WHERE d.course_id = %s
              AND (bd.document_id IS NOT NULL OR d.applies_to_all_blocks = TRUE)
            ORDER BY d.id
            """,
            (block_id, course_id),
        )
        return [int(r[0]) for r in cur.fetchall()]


def create_block(
    conn: psycopg.Connection,
    course_id: int,
    name: str,
    goal: Optional[str] = None,
    description: Optional[str] = None,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 FROM course_blocks WHERE course_id = %s;",
            (course_id,),
        )
        position = cur.fetchone()[0]
        cur.execute(
            """
            INSERT INTO course_blocks (course_id, name, goal, description, position)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, course_id, name, goal, position, created_at, description;
            """,
            (course_id, name, goal, description, position),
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
    description: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE course_blocks
            SET name = COALESCE(%s, name),
                goal = COALESCE(%s, goal),
                description = COALESCE(%s, description)
            WHERE id = %s AND course_id = %s
            RETURNING id, course_id, name, goal, position, created_at, description;
            """,
            (name, goal, description, block_id, course_id),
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


def add_block_document(conn: psycopg.Connection, block_id: int, course_id: int, document_id: int) -> bool:
    """Put one text in a kursusgang, leaving the texts already there."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO block_documents (block_id, document_id)
            SELECT b.id, d.id FROM course_blocks b JOIN documents d ON d.course_id = b.course_id
            WHERE b.id = %s AND b.course_id = %s AND d.id = %s
            ON CONFLICT DO NOTHING
            RETURNING document_id;
            """,
            (block_id, course_id, document_id),
        )
        return cur.fetchone() is not None


def save_block_plan(
    conn: psycopg.Connection,
    block_id: int,
    teachers: list[str],
    items: list[dict[str, Any]],
) -> None:
    """Replace a kursusgang's plan. A text already found for an address is
    kept for the item with that address -- a file fetched from Moodle -- and
    the rest are found again by matching, so a plan read twice keeps what the
    first one had found."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO block_plans (block_id, teachers, imported_at) VALUES (%s, %s, NOW())
            ON CONFLICT (block_id) DO UPDATE SET teachers = EXCLUDED.teachers, imported_at = NOW();
            """,
            (block_id, json.dumps(teachers)),
        )
        cur.execute(
            """
            SELECT url, document_id FROM block_plan_items
            WHERE block_id = %s AND url IS NOT NULL AND document_id IS NOT NULL;
            """,
            (block_id,),
        )
        found_by_url = {str(row[0]): int(row[1]) for row in cur.fetchall()}
        cur.execute("DELETE FROM block_plan_items WHERE block_id = %s;", (block_id,))
        for position, item in enumerate(items):
            cur.execute(
                """
                INSERT INTO block_plan_items (block_id, position, label, role, kind, url, ext, covers, document_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    block_id, position, item["label"], item["role"], item["kind"],
                    item.get("url"), item.get("ext"), json.dumps(item.get("covers") or []),
                    found_by_url.get(str(item.get("url"))) if item.get("url") else None,
                ),
            )


def set_plan_item_document_by_url(conn: psycopg.Connection, block_id: int, url: str, document_id: int) -> int:
    """Put a fetched file against the plan item it was fetched for."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE block_plan_items SET document_id = %s WHERE block_id = %s AND url = %s;",
            (document_id, block_id, url),
        )
        return cur.rowcount or 0


def list_course_plan(conn: psycopg.Connection, course_id: int) -> dict[int, dict[str, Any]]:
    """Each planned kursusgang of a course: its teachers and its texts."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT p.block_id, p.teachers
            FROM block_plans p JOIN course_blocks b ON b.id = p.block_id
            WHERE b.course_id = %s;
            """,
            (course_id,),
        )
        plans: dict[int, dict[str, Any]] = {
            int(row[0]): {"teachers": _decode_json_list(row[1]), "items": []} for row in cur.fetchall()
        }
        cur.execute(
            """
            SELECT i.id, i.block_id, i.label, i.role, i.kind, i.url, i.ext, i.covers, i.document_id
            FROM block_plan_items i JOIN course_blocks b ON b.id = i.block_id
            WHERE b.course_id = %s
            ORDER BY i.block_id, i.position;
            """,
            (course_id,),
        )
        for row in cur.fetchall():
            plan = plans.setdefault(int(row[1]), {"teachers": [], "items": []})
            plan["items"].append({
                "id": row[0], "label": row[2], "role": row[3], "kind": row[4], "url": row[5],
                "ext": row[6], "covers": _decode_json_list(row[7]), "document_id": row[8],
            })
    return plans


def set_plan_item_document(conn: psycopg.Connection, item_id: int, document_id: Optional[int]) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE block_plan_items SET document_id = %s WHERE id = %s;", (document_id, item_id))


def _decode_json_list(raw: object) -> list[Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    return list(raw) if isinstance(raw, list) else []


def set_document_slides(conn: psycopg.Connection, document_id: int, course_id: Optional[int], is_slides: bool) -> bool:
    """Mark a text as slides or not. course_id None is for RUCAI's own use
    (a Moodle file listed as slides), not a teacher's request."""
    with conn.cursor() as cur:
        if course_id is None:
            cur.execute("UPDATE documents SET is_slides = %s WHERE id = %s RETURNING id;", (is_slides, document_id))
        else:
            cur.execute(
                "UPDATE documents SET is_slides = %s WHERE id = %s AND course_id = %s RETURNING id;",
                (is_slides, document_id, course_id),
            )
        return bool(cur.fetchone())


def slide_document_ids(conn: psycopg.Connection, document_ids: list[int]) -> set[int]:
    """Which of these texts are slides."""
    ids = [int(i) for i in document_ids if i is not None]
    if not ids:
        return set()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM documents WHERE id = ANY(%s) AND is_slides;", (ids,))
        return {int(r[0]) for r in cur.fetchall()}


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
    include_slides: bool = False,
) -> int:
    """Freeze only the documents belonging to one teaching block -- without
    its slides, unless the teacher chose to give them to the students."""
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
              AND c.chunk_role <> 'draft'
              AND (%s OR NOT d.is_slides)
            RETURNING id;
            """,
            (instance_id, block_id, source_course_id, include_slides),
        )
        return len(cur.fetchall())


def refresh_instance_document_chunks(conn: psycopg.Connection, document_id: int) -> int:
    """Give every published window that holds this document its new passages.

    A window keeps a frozen copy of its texts, so re-reading a document in the
    course would not reach the students. Only windows that already hold the
    document are touched -- the set of texts a window was published with does
    not change -- and each keeps the name the document had when published.
    Returns the number of windows updated.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT instance_id, MIN(filename)
            FROM bot_instance_chunks
            WHERE source_document_id = %s
            GROUP BY instance_id
            """,
            (document_id,),
        )
        windows = cur.fetchall()
        for instance_id, filename in windows:
            cur.execute(
                "DELETE FROM bot_instance_chunks WHERE instance_id = %s AND source_document_id = %s",
                (instance_id, document_id),
            )
            cur.execute(
                """
                INSERT INTO bot_instance_chunks (
                    instance_id, source_document_id, filename,
                    page_start, chunk_index, chunk_role, content, embedding
                )
                SELECT %s, c.document_id, %s, c.page_start, c.chunk_index, c.chunk_role, c.content, c.embedding
                FROM chunks c
                WHERE c.document_id = %s
                """,
                (instance_id, filename, document_id),
            )
    return len(windows)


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


def summarise_user_content(conn: psycopg.Connection, owner_username: str) -> dict[str, int]:
    """What one user's account currently holds, for the deletion dialog.

    A count is shown before anything is deleted, because "delete my data" is
    only a meaningful choice if you can see what it covers.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
              (SELECT count(*) FROM courses WHERE owner_username = %(u)s),
              (SELECT count(*) FROM documents d JOIN courses c ON c.id = d.course_id
                 WHERE c.owner_username = %(u)s),
              (SELECT count(*) FROM bot_instances WHERE owner_username = %(u)s),
              (SELECT count(*) FROM chat_conversations WHERE owner_username = %(u)s),
              (SELECT count(*) FROM sparring_conversations WHERE owner_username = %(u)s),
              (SELECT count(*) FROM student_chat_conversations sc
                 JOIN bot_instances i ON i.id = sc.instance_id
                 WHERE i.owner_username = %(u)s);
            """,
            {"u": owner_username},
        )
        row = cur.fetchone() or (0, 0, 0, 0, 0, 0)
    return {
        "courses": int(row[0]),
        "documents": int(row[1]),
        "instances": int(row[2]),
        "chat_conversations": int(row[3]),
        "sparring_conversations": int(row[4]),
        "student_conversations": int(row[5]),
    }


def delete_user_conversations(conn: psycopg.Connection, owner_username: str) -> dict[str, int]:
    """Erase the teacher's own chats and sparring, keeping courses and material.

    The lighter of the two choices: someone who wants their questions gone
    should not have to throw away the course they spent an afternoon building.
    Messages go with their conversation through ON DELETE CASCADE.
    """
    counts: dict[str, int] = {}
    with conn.cursor() as cur:
        # The teacher's own conversations, on their courses and on shared
        # ones; a co-teacher's conversations on the teacher's course stay.
        for table in ("chat_conversations", "sparring_conversations"):
            cur.execute(f"DELETE FROM {table} WHERE owner_username = %s;", (owner_username,))
            counts[table] = cur.rowcount
        # Generated from the group's own texts, so it goes with the
        # conversations rather than staying behind with the project.
        # Supervision projects are never shared.
        cur.execute(
            "DELETE FROM supervision_notes WHERE course_id IN"
            " (SELECT id FROM courses WHERE owner_username = %s);",
            (owner_username,),
        )
        counts["supervision_notes"] = cur.rowcount
        # Messages predating the conversation tables carry only a course_id.
        cur.execute(
            "DELETE FROM chat_messages WHERE conversation_id IS NULL AND course_id IN"
            " (SELECT id FROM courses WHERE owner_username = %s);",
            (owner_username,),
        )
        counts["loose_messages"] = cur.rowcount
    return counts


def delete_user_content(conn: psycopg.Connection, owner_username: str) -> dict[str, object]:
    """Erase everything the user owns, returning the upload dirs to remove.

    Student windows are deleted first: the per-course endpoint refuses while
    any are live, which is right for an accidental click on one course and
    wrong for someone deliberately clearing their whole account.

    Files are not touched here -- the caller removes the directories named in
    the result, so a database rollback can never leave the material deleted.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM courses WHERE owner_username = %s;", (owner_username,))
        course_ids = [int(r[0]) for r in cur.fetchall()]

        # The windows on the teacher's own courses. Windows they published on
        # a colleague's course belong to that course and stay.
        cur.execute("DELETE FROM bot_instances WHERE source_course_id = ANY(%s);", (course_ids,))
        instances = cur.rowcount
        # Leave every shared course, taking their own conversations with them.
        cur.execute("DELETE FROM course_members WHERE username = %s;", (owner_username,))
        for table in ("chat_conversations", "sparring_conversations"):
            cur.execute(f"DELETE FROM {table} WHERE owner_username = %s;", (owner_username,))
        # What they wrote on colleagues' notice boards goes with them.
        cur.execute("DELETE FROM board_posts WHERE author = %s;", (owner_username,))
        cur.execute("DELETE FROM board_reads WHERE username = %s;", (owner_username,))
        cur.execute("DELETE FROM courses WHERE owner_username = %s;", (owner_username,))
        courses = cur.rowcount
        cur.execute("DELETE FROM usage_events WHERE username = %s;", (owner_username,))
        usage = cur.rowcount
    return {
        "courses": courses,
        "instances": instances,
        "usage_events": usage,
        "course_ids": course_ids,
    }


def read_document_text(
    conn: psycopg.Connection, document_id: int, max_chars: int = 24000
) -> str:
    """The document's content in reading order, capped.

    Feedback on a draft has to read the draft, not a sample of it -- but a
    long project report would swamp the context, so the tail is dropped rather
    than the middle: the problem formulation and the argument that follows it
    are what supervision feedback turns on, and they come first.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT content
            FROM chunks
            WHERE document_id = %s AND chunk_role IN ('content', 'draft')
            ORDER BY chunk_index;
            """,
            (document_id,),
        )
        parts: list[str] = []
        used = 0
        for (content,) in cur.fetchall():
            text = (content or "").strip()
            if not text:
                continue
            if used + len(text) > max_chars:
                parts.append(text[: max(0, max_chars - used)])
                break
            parts.append(text)
            used += len(text)
    return "\n\n".join(parts).strip()


def get_instance_opening_hours(conn: psycopg.Connection, instance_id: int) -> Optional[list]:
    """The window's opening hours as stored, or None for always open."""
    with conn.cursor() as cur:
        cur.execute("SELECT opening_hours FROM bot_instances WHERE id = %s;", (instance_id,))
        row = cur.fetchone()
    if not row or row[0] is None:
        return None
    value = row[0]
    # psycopg returns JSONB parsed; a driver that hands back text still works.
    return json.loads(value) if isinstance(value, str) else value


def set_instance_opening_hours(
    conn: psycopg.Connection, instance_id: int, owner_username: str, hours: Optional[list]
) -> bool:
    """Store opening hours for one of the owner's windows; [] or None clears them."""
    payload = json.dumps(hours, ensure_ascii=False) if hours else None
    with conn.cursor() as cur:
        cur.execute(
            f"""
            UPDATE bot_instances i SET opening_hours = %(p)s::jsonb
            WHERE id = %(i)s AND i.source_course_id IN {ACCESSIBLE_COURSES_SQL}
            RETURNING id;
            """,
            {"p": payload, "i": instance_id, "u": owner_username},
        )
        return cur.fetchone() is not None


def opening_hours_for_owner(conn: psycopg.Connection, owner_username: str) -> dict[int, Optional[list]]:
    """Opening hours for every window a teacher owns, keyed by window id.

    Kept apart from list_bot_instances_for_owner, whose rows are mapped by
    position: adding a column there would shift every field after it.
    """
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id, opening_hours FROM bot_instances i WHERE i.source_course_id IN {ACCESSIBLE_COURSES_SQL};",
            {"u": owner_username},
        )
        out: dict[int, Optional[list]] = {}
        for instance_id, value in cur.fetchall():
            if value is None:
                out[int(instance_id)] = None
            else:
                out[int(instance_id)] = json.loads(value) if isinstance(value, str) else value
    return out


def get_block(conn: psycopg.Connection, block_id: int, course_id: int) -> Optional[dict[str, Any]]:
    """One block of a course, including the teacher's description of it."""
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {_BLOCK_COLUMNS} FROM course_blocks b WHERE b.id = %s AND b.course_id = %s;",
            (block_id, course_id),
        )
        row = cur.fetchone()
    return _block_row_to_dict(row) if row else None


# ---- supervision notes -------------------------------------------------------

def _supervision_note_row(row: tuple) -> dict[str, Any]:
    sources = row[8]
    if isinstance(sources, str):
        try:
            sources = json.loads(sources)
        except ValueError:
            sources = []
    return {
        "id": int(row[0]),
        "course_id": int(row[1]),
        "kind": row[2],
        "block_id": int(row[3]) if row[3] is not None else None,
        "document_id": int(row[4]) if row[4] is not None else None,
        "input_text": row[5],
        "note": row[6],
        "content": row[7],
        "sources": sources or [],
        "created_at": row[9].isoformat() if hasattr(row[9], "isoformat") else row[9],
    }


_SUPERVISION_NOTE_COLUMNS = (
    "id, course_id, kind, block_id, document_id, input_text, note, content, sources, created_at"
)


def create_supervision_note(
    conn: psycopg.Connection,
    course_id: int,
    kind: str,
    content: str,
    *,
    sources: list[dict[str, Any]] | None = None,
    input_text: str = "",
    note: str = "",
    block_id: Optional[int] = None,
    document_id: Optional[int] = None,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO supervision_notes
                (course_id, kind, block_id, document_id, input_text, note, content, sources)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            RETURNING {_SUPERVISION_NOTE_COLUMNS};
            """,
            (course_id, kind, block_id, document_id, input_text, note, content,
             json.dumps(sources or [], ensure_ascii=False, default=str)),
        )
        return _supervision_note_row(cur.fetchone())


def list_supervision_notes(
    conn: psycopg.Connection, course_id: int, kind: Optional[str] = None
) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        if kind:
            cur.execute(
                f"SELECT {_SUPERVISION_NOTE_COLUMNS} FROM supervision_notes"
                " WHERE course_id = %s AND kind = %s ORDER BY created_at DESC, id DESC;",
                (course_id, kind),
            )
        else:
            cur.execute(
                f"SELECT {_SUPERVISION_NOTE_COLUMNS} FROM supervision_notes"
                " WHERE course_id = %s ORDER BY created_at DESC, id DESC;",
                (course_id,),
            )
        return [_supervision_note_row(r) for r in cur.fetchall()]


def delete_supervision_note(conn: psycopg.Connection, course_id: int, note_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM supervision_notes WHERE id = %s AND course_id = %s;",
            (note_id, course_id),
        )
        return cur.rowcount > 0


# ---- a teacher's own chat-window roles ------------------------------------------

def list_instruction_templates(conn: psycopg.Connection, owner_username: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, name, instructions, description FROM instruction_templates
            WHERE owner_username = %s ORDER BY name, id;
            """,
            (owner_username,),
        )
        return [
            {"id": int(r[0]), "name": r[1], "instructions": r[2], "description": r[3] or ""}
            for r in cur.fetchall()
        ]


def create_instruction_template(
    conn: psycopg.Connection, owner_username: str, name: str, instructions: str, description: str = ""
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO instruction_templates (owner_username, name, instructions, description)
            VALUES (%s, %s, %s, %s) RETURNING id;
            """,
            (owner_username, name, instructions, description),
        )
        return {"id": int(cur.fetchone()[0]), "name": name, "instructions": instructions, "description": description}


def update_instruction_template(
    conn: psycopg.Connection,
    owner_username: str,
    template_id: int,
    name: str,
    instructions: str,
    description: str = "",
) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE instruction_templates SET name = %s, instructions = %s, description = %s
            WHERE id = %s AND owner_username = %s;
            """,
            (name, instructions, description, template_id, owner_username),
        )
        return cur.rowcount > 0


def delete_instruction_template(conn: psycopg.Connection, owner_username: str, template_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM instruction_templates WHERE id = %s AND owner_username = %s;",
            (template_id, owner_username),
        )
        return cur.rowcount > 0


# ---- Rød tråd (beta) -----------------------------------------------------------

def _json_or_none(value: Any) -> Any:
    if value is None:
        return None
    return json.loads(value) if isinstance(value, str) else value


def get_redthread(conn: psycopg.Connection, course_id: int, *, for_update: bool = False) -> dict[str, Any]:
    """The course's red-thread analysis, or an empty one."""
    with conn.cursor() as cur:
        if for_update:
            cur.execute("SELECT id FROM courses WHERE id = %s FOR UPDATE;", (course_id,))
        cur.execute(
            """
            SELECT setup, status, progress, result, error, updated_at
            FROM redthread_analyses WHERE course_id = %s;
            """,
            (course_id,),
        )
        row = cur.fetchone()
    if not row:
        return {"setup": None, "status": "none", "progress": None, "result": None, "error": None, "updated_at": None}
    return {
        "setup": _json_or_none(row[0]),
        "status": row[1],
        "progress": _json_or_none(row[2]),
        "result": _json_or_none(row[3]),
        "error": row[4],
        "updated_at": row[5],
    }


def save_redthread_setup(conn: psycopg.Connection, course_id: int, setup: dict[str, Any]) -> None:
    """Store a (proposed or approved) setup. An earlier result stays until
    the next run replaces it, so the teacher can still read it."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO redthread_analyses (course_id, setup, status, updated_at)
            VALUES (%s, %s::jsonb, 'none', NOW())
            ON CONFLICT (course_id) DO UPDATE
            SET setup = EXCLUDED.setup, updated_at = NOW();
            """,
            (course_id, json.dumps(setup, ensure_ascii=False)),
        )


def set_redthread_state(
    conn: psycopg.Connection,
    course_id: int,
    status: str,
    *,
    progress: Optional[dict[str, Any]] = None,
    result: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
    keep_result: bool = True,
) -> None:
    """Move an analysis along. keep_result leaves the stored result alone
    when none is given, so a run in progress does not blank the last one."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO redthread_analyses (course_id, status, progress, result, error, updated_at)
            VALUES (%s, %s, %s::jsonb, %s::jsonb, %s, NOW())
            ON CONFLICT (course_id) DO UPDATE
            SET status = EXCLUDED.status,
                progress = EXCLUDED.progress,
                result = CASE WHEN %s AND EXCLUDED.result IS NULL
                              THEN redthread_analyses.result ELSE EXCLUDED.result END,
                error = EXCLUDED.error,
                updated_at = NOW();
            """,
            (
                course_id, status,
                json.dumps(progress, ensure_ascii=False) if progress is not None else None,
                json.dumps(result, ensure_ascii=False) if result is not None else None,
                error, keep_result,
            ),
        )
