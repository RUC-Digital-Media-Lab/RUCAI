from typing import Any, Dict, List, Optional

from pgvector import Vector

from .config import Settings
from .db import get_connection
from .embeddings import embed_text


def search_chunks(
    query: str,
    settings: Settings,
    top_k: int,
    course_id: int,
    *,
    diversify_by_document: bool = False,
    max_per_document: int = 2,
    candidate_multiplier: int = 8,
    include_reference_chunks: bool = False,
    filename_tokens: List[str] | None = None,
) -> List[Dict[str, Any]]:
    if not query.strip():
        return []

    embedding = Vector(embed_text(query, settings))

    candidate_limit = max(top_k, top_k * max(1, candidate_multiplier))

    filename_tokens = [t.strip().lower() for t in (filename_tokens or []) if t and t.strip()]
    filename_filter_sql = ""
    filename_filter_params: List[object] = []
    if filename_tokens:
        clauses = []
        for token in filename_tokens:
            clauses.append("(LOWER(d.filename) LIKE %s OR LOWER(COALESCE(d.display_name, '')) LIKE %s)")
            filename_filter_params.extend([f"%{token}%", f"%{token}%"])
        filename_filter_sql = " AND (" + " OR ".join(clauses) + ")"

    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    COALESCE(NULLIF(d.display_name, ''), d.filename) AS filename,
                    d.path,
                    d.id AS document_id,
                    c.page_start,
                    c.page_end,
                    c.chunk_index,
                    c.chunk_role,
                    c.content,
                    (c.embedding <=> %s) AS distance
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                  AND c.chunk_role = %s
                  AND d.course_id = %s
                  {filename_filter_sql}
                ORDER BY c.embedding <=> %s
                LIMIT %s;
                """,
                tuple(
                    [
                    embedding,
                    "reference" if include_reference_chunks else "content",
                    course_id,
                    *filename_filter_params,
                    embedding,
                    candidate_limit,
                    ]
                ),
            )
            rows = cur.fetchall()

    results = []
    for row in rows:
        results.append(
            {
                "filename": row[0],
                "path": row[1],
                "document_id": row[2],
                "page_start": row[3],
                "page_end": row[4],
                "chunk_index": row[5],
                "chunk_role": row[6],
                "content": row[7],
                "distance": float(row[8]) if row[8] is not None else None,
            }
        )

    if not diversify_by_document:
        return results[:top_k]

    # Keep relevance ordering but prevent one document from dominating.
    per_doc_used: Dict[str, int] = {}
    selected: List[Dict[str, Any]] = []
    for item in results:
        key = str(item["path"])
        used = per_doc_used.get(key, 0)
        if used >= max(1, max_per_document):
            continue
        selected.append(item)
        per_doc_used[key] = used + 1
        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        seen_ids = {id(x) for x in selected}
        for item in results:
            if id(item) in seen_ids:
                continue
            selected.append(item)
            if len(selected) >= top_k:
                break

    return selected


def list_course_representative_chunks(
    settings: Settings,
    course_id: int,
    *,
    limit_sources: int = 20,
) -> List[Dict[str, Any]]:
    """Return one early content chunk per uploaded course document.

    This is used for broad curriculum-synthesis questions where coverage across
    the uploaded syllabus matters more than pure nearest-neighbour similarity.
    """
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (d.id)
                    d.filename,
                    d.path,
                    c.page_start,
                    c.page_end,
                    c.chunk_index,
                    c.chunk_role,
                    c.content
                FROM documents d
                JOIN chunks c ON c.document_id = d.id
                WHERE d.course_id = %s
                  AND c.chunk_role = 'content'
                  AND c.content IS NOT NULL
                  AND length(trim(c.content)) > 0
                ORDER BY d.id, c.chunk_index ASC
                LIMIT %s;
                """,
                (course_id, max(1, int(limit_sources))),
            )
            rows = cur.fetchall()

    return [
        {
            "filename": row[0],
            "path": row[1],
            "page_start": row[2],
            "page_end": row[3],
            "chunk_index": row[4],
            "chunk_role": row[5],
            "content": row[6],
            "distance": 0.95,
            "coverage_source": True,
        }
        for row in rows
    ]


def search_instance_chunks(
    query: str,
    settings: Settings,
    top_k: int,
    instance_id: int,
    include_reference_chunks: bool = False,
    filename_tokens: List[str] | None = None,
    library_id: Optional[int] = None,
    library_only: bool = False,
) -> List[Dict[str, Any]]:
    if not query.strip():
        return []

    embedding = Vector(embed_text(query, settings))

    filename_tokens = [t.strip().lower() for t in (filename_tokens or []) if t and t.strip()]
    filename_filter_sql = ""
    filename_filter_params: List[object] = []
    if filename_tokens:
        clauses = []
        for token in filename_tokens:
            clauses.append("LOWER(filename) LIKE %s")
            filename_filter_params.append(f"%{token}%")
        filename_filter_sql = " AND (" + " OR ".join(clauses) + ")"

    with get_connection(settings) as conn:
        # The library is decided by the caller: students switch it on per
        # question rather than it being fixed when the window was published.
        with conn.cursor() as cur:
            role = "reference" if include_reference_chunks else "content"
            if library_id:
                # Query the two corpora separately and reserve most slots for the
                # course's own material. A shared library is typically far larger
                # than a course corpus (thousands of chunks against dozens), so a
                # single ranked UNION lets the library crowd out the very texts
                # the teacher chose for this course.
                lib_filter = filename_filter_sql.replace("LOWER(filename)", "LOWER(d.filename)")
                cur.execute(
                    f"""
                    SELECT filename, page_start, chunk_index, chunk_role, content,
                           source_document_id, (embedding <=> %s) AS distance
                    FROM bot_instance_chunks
                    WHERE embedding IS NOT NULL
                      AND chunk_role = %s
                      AND instance_id = %s
                      {filename_filter_sql}
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    tuple([embedding, role, instance_id, *filename_filter_params, embedding, top_k]),
                )
                course_rows = [tuple(r) + ("course",) for r in cur.fetchall()]
                cur.execute(
                    f"""
                    SELECT COALESCE(NULLIF(d.display_name, ''), d.filename), c.page_start,
                           c.chunk_index, c.chunk_role, c.content, d.id, (c.embedding <=> %s) AS distance
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.embedding IS NOT NULL
                      AND c.chunk_role = %s
                      AND d.course_id = %s
                      {lib_filter}
                    ORDER BY c.embedding <=> %s
                    LIMIT %s;
                    """,
                    tuple([embedding, role, library_id, *filename_filter_params, embedding, top_k]),
                )
                library_rows = [tuple(r) + ("library",) for r in cur.fetchall()]

                if library_only:
                    # Asking about project work itself: the syllabus would only
                    # dilute the answer, so it is left out entirely.
                    chosen = library_rows[:top_k]
                else:
                    course_quota = max(1, -(-top_k * 2 // 3))  # ceil(top_k * 2/3)
                    chosen = course_rows[:course_quota]
                    chosen += library_rows[: max(0, top_k - len(chosen))]
                    # Anything still free goes to whichever corpus has more to offer.
                    if len(chosen) < top_k:
                        chosen += course_rows[course_quota : course_quota + (top_k - len(chosen))]
                rows = sorted(chosen, key=lambda r: r[6] if r[6] is not None else 1e9)[:top_k]
            else:
                cur.execute(
                    f"""
                    SELECT
                        filename,
                        page_start,
                        chunk_index,
                        chunk_role,
                        content,
                        source_document_id,
                        (embedding <=> %s) AS distance,
                        'course' AS origin
                    FROM bot_instance_chunks
                    WHERE embedding IS NOT NULL
                      AND chunk_role = %s
                      AND instance_id = %s
                      {filename_filter_sql}
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    tuple(
                        [
                            embedding,
                            role,
                            instance_id,
                            *filename_filter_params,
                            embedding,
                            top_k,
                        ]
                    ),
                )
                rows = cur.fetchall()

    return [
        {
            "filename": row[0],
            "page_start": row[1],
            "chunk_index": row[2],
            "chunk_role": row[3],
            "content": row[4],
            "document_id": row[5],
            "distance": float(row[6]) if row[6] is not None else None,
            "origin": row[7],
        }
        for row in rows
    ]


def list_instance_representative_chunks(
    settings: Settings,
    instance_id: int,
    *,
    limit_sources: int = 20,
) -> List[Dict[str, Any]]:
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (filename)
                    filename,
                    page_start,
                    chunk_index,
                    chunk_role,
                    content
                FROM bot_instance_chunks
                WHERE instance_id = %s
                  AND chunk_role = 'content'
                  AND content IS NOT NULL
                  AND length(trim(content)) > 0
                ORDER BY filename, chunk_index ASC
                LIMIT %s;
                """,
                (instance_id, max(1, int(limit_sources))),
            )
            rows = cur.fetchall()

    return [
        {
            "filename": row[0],
            "page_start": row[1],
            "chunk_index": row[2],
            "chunk_role": row[3],
            "content": row[4],
            "distance": 0.95,
            "coverage_source": True,
        }
        for row in rows
    ]
