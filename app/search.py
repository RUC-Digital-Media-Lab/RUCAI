import functools
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from pgvector import Vector

from .config import Settings
from .content_roles import FUNCTION_WORDS
from .db import get_connection, slide_document_ids

logger = logging.getLogger(__name__)
from .embeddings import embed_text


# ---- hybrid search ------------------------------------------------------------
# Passages used to be found by meaning alone (embeddings). Meaning search is
# good at paraphrase and poor at the exact words a question turns on: a name
# ("Morelli"), a database ("Infomedia"), a tool ("Method52"). In a 360-page
# book the one passage naming Infomedia lost to dozens that were merely about
# media. Every search now also looks for the question's own words, and the
# two rankings are merged by reciprocal rank fusion: a passage high on either
# list rises, one high on both rises most.

# Words that say what kind of question it is rather than what it is about.
_QUESTION_WORDS = frozenset("""
hvad hvordan hvorfor hvilke hvilken hvilket hvem hvornår hvor står handler siger mener betyder betyde
forklar beskriv opsummer sammenfat teksten tekst teksterne kapitel kapitlet artiklen artikel bogen
noget nogle ifølge bruges bruge brug gøre giver findes kunne skulle være have også eller mellem
what which when where does about explain describe summarise summarize text texts chapter article book
according used use mean means meaning there their would should could have with from into
""".split())
_RRF_K = 60  # the constant from Cormack et al. (2009); larger damps the top ranks
_MAX_KEYWORDS = 8
# Only words in at most this share of the searched passages lift a passage.
# Postgres ranks by how often words occur, not how rare they are, so in a
# first version "indholdsanalyse" (everywhere) outranked "Infomedia" (in one
# passage), and the word ranking pushed good meaning matches down. Counting
# each word's passages first gives the BM25 idea of weighting by rarity.
_MAX_TERM_SHARE = 0.05
_MIN_TERM_LIMIT = 3
# A word in this few passages is what the question is about ("Hvad bruges
# Infomedia til?"): a passage with it is kept even when its text would not
# otherwise make the cut (see select_source_first_contexts in app/chat.py).
_VERY_RARE_MAX = 3


def contains_term(content: str, terms: List[str]) -> bool:
    text = str(content or "").lower()
    return any(re.search(r"(?<![^\W_])" + re.escape(t), text) for t in terms)


def keyword_terms(text: str) -> List[str]:
    """The content words of a question: no small words, no question words."""
    terms: List[str] = []
    for word in re.findall(r"[^\W_]+", str(text or "").lower()):
        if len(word) < 4 or word.isdigit() or word in FUNCTION_WORDS or word in _QUESTION_WORDS:
            continue
        if word not in terms:
            terms.append(word)
    return terms[:_MAX_KEYWORDS]


def keyword_ranking(
    cur,
    *,
    query: str,
    select_cols: str,
    tsv: str,
    from_where: str,
    params: List[object],
    embedding: object,
    limit: int,
) -> Tuple[List[tuple], List[str]]:
    """Passages ranked by the question's rare words, rarest counting most,
    and the question's very rare words.

    `select_cols` ends with a distance expression taking `embedding`;
    `from_where` is the FROM ... WHERE of the searched passages, with
    `params`. Each term matches as a prefix ("reliabilitet" finds
    "reliabiliteten").
    """
    terms = keyword_terms(query)
    if not terms:
        return [], []
    patterns = [f"{t}:*" for t in terms]
    counts = ", ".join(f"count(*) FILTER (WHERE {tsv} @@ to_tsquery('simple', %s))" for _ in patterns)
    cur.execute(f"SELECT count(*), {counts} {from_where}", tuple([*patterns, *params]))
    row = cur.fetchone()
    total, frequencies = int(row[0] or 0), [int(x or 0) for x in row[1:]]
    if not total:
        return [], []
    ceiling = max(_MIN_TERM_LIMIT, _MAX_TERM_SHARE * total)
    rare = [
        (pattern, math.log((total - df + 0.5) / (df + 0.5) + 1.0))
        for pattern, df in zip(patterns, frequencies)
        if 0 < df <= ceiling
    ]
    very_rare = [t for t, df in zip(terms, frequencies) if 0 < df <= _VERY_RARE_MAX]
    if not rare:
        return [], very_rare
    weight_sql = " + ".join(f"%s * ({tsv} @@ to_tsquery('simple', %s))::int" for _ in rare)
    weight_params: List[object] = [x for pattern, idf in rare for x in (idf, pattern)]
    any_rare = " | ".join(pattern for pattern, _ in rare)
    cur.execute(
        f"SELECT {select_cols}, ({weight_sql}) AS keyword_score {from_where} "
        f"AND {tsv} @@ to_tsquery('simple', %s) ORDER BY keyword_score DESC LIMIT %s",
        tuple([embedding, *weight_params, *params, any_rare, limit]),
    )
    return [tuple(r)[:-1] for r in cur.fetchall()], very_rare


def fuse_rankings(*rankings: List[Tuple[Any, Any]]) -> List[Tuple[Any, float]]:
    """Reciprocal rank fusion of several ranked lists of (key, item).

    Returns (item, score) best first. An item keeps the first version seen.
    """
    scores: Dict[Any, float] = {}
    items: Dict[Any, Any] = {}
    for ranking in rankings:
        for rank, (key, item) in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
            items.setdefault(key, item)
    return sorted(((items[k], v) for k, v in scores.items()), key=lambda pair: -pair[1])


def _course_ids(course_id: Any) -> List[int]:
    """One course, or several searched as one -- a course and the shared PPL
    literature, when a teacher switches it on in "Chat med pensum"."""
    if isinstance(course_id, (list, tuple, set)):
        return [int(c) for c in course_id]
    return [int(course_id)]


def mark_slides(settings: Settings, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mark each passage from the teacher's slides (is_slides), so the prompt
    can tell the model what it is reading. The shared literature is never
    slides. Without the mark the answer still comes."""
    ids = {r.get("document_id") for r in rows if r.get("document_id") is not None and r.get("origin") != "library"}
    slides: set = set()
    if ids:
        try:
            with get_connection(settings) as conn:
                slides = slide_document_ids(conn, list(ids))
        except Exception:
            logger.warning("Could not tell which passages are slides", exc_info=True)
            slides = set()
    for r in rows:
        r["is_slides"] = r.get("origin") != "library" and r.get("document_id") in slides
    return rows


def _marking_slides(search):
    @functools.wraps(search)
    def wrapper(query: str, settings: Settings, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        return mark_slides(settings, search(query, settings, *args, **kwargs))
    return wrapper


@_marking_slides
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
    document_ids: List[int] | None = None,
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
    if document_ids:
        filename_filter_sql += " AND d.id = ANY(%s)"
        filename_filter_params.append([int(i) for i in document_ids])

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
                  AND d.course_id = ANY(%s)
                  {filename_filter_sql}
                ORDER BY c.embedding <=> %s
                LIMIT %s;
                """,
                tuple(
                    [
                    embedding,
                    "reference" if include_reference_chunks else "content",
                    _course_ids(course_id),
                    *filename_filter_params,
                    embedding,
                    candidate_limit,
                    ]
                ),
            )
            rows = cur.fetchall()
            keyword_rows, very_rare = keyword_ranking(
                cur,
                query=query,
                select_cols=(
                    "COALESCE(NULLIF(d.display_name, ''), d.filename), d.path, d.id, c.page_start, "
                    "c.page_end, c.chunk_index, c.chunk_role, c.content, (c.embedding <=> %s)"
                ),
                tsv="c.content_tsv",
                from_where=(
                    "FROM chunks c JOIN documents d ON d.id = c.document_id "
                    "WHERE c.embedding IS NOT NULL AND c.chunk_role = %s AND d.course_id = ANY(%s) "
                    + filename_filter_sql
                ),
                params=["reference" if include_reference_chunks else "content", _course_ids(course_id), *filename_filter_params],
                embedding=embedding,
                limit=candidate_limit,
            )

    def as_item(row: tuple, keyword_hit: bool) -> Dict[str, Any]:
        return {
            "filename": row[0],
            "path": row[1],
            "document_id": row[2],
            "page_start": row[3],
            "page_end": row[4],
            "chunk_index": row[5],
            "chunk_role": row[6],
            "content": row[7],
            "distance": float(row[8]) if row[8] is not None else None,
            "keyword_hit": keyword_hit,
        }

    keyword_keys = {(r[2], r[5]) for r in keyword_rows}
    results = []
    for item, score in fuse_rankings(
        [((r[2], r[5]), r) for r in rows],
        [((r[2], r[5]), r) for r in keyword_rows],
    ):
        entry = as_item(item, (item[2], item[5]) in keyword_keys)
        entry["score"] = score
        entry["rare_hit"] = bool(very_rare) and contains_term(entry["content"], very_rare)
        results.append(entry)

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
    document_ids: List[int] | None = None,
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
                    c.content,
                    d.id
                FROM documents d
                JOIN chunks c ON c.document_id = d.id
                WHERE d.course_id = ANY(%s)
                  AND c.chunk_role = 'content'
                  AND c.content IS NOT NULL
                  AND length(trim(c.content)) > 0
                  AND (%s::bigint[] IS NULL OR d.id = ANY(%s::bigint[]))
                ORDER BY d.id, c.chunk_index ASC
                LIMIT %s;
                """,
                (_course_ids(course_id), document_ids, document_ids, max(1, int(limit_sources))),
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
            "document_id": row[7],
            "distance": 0.95,
            "coverage_source": True,
        }
        for row in rows
    ]


@_marking_slides
def search_instance_chunks(
    query: str,
    settings: Settings,
    top_k: int,
    instance_id: int,
    include_reference_chunks: bool = False,
    filename_tokens: List[str] | None = None,
    library_id: Optional[int] = None,
    library_only: bool = False,
    document_ids: List[int] | None = None,
) -> List[Dict[str, Any]]:
    if not query.strip():
        return []

    embedding = Vector(embed_text(query, settings))
    rare_terms: List[str] = []  # the question's very rare words, filled by the word search

    filename_tokens = [t.strip().lower() for t in (filename_tokens or []) if t and t.strip()]
    filename_filter_sql = ""
    filename_filter_params: List[object] = []
    if filename_tokens:
        clauses = []
        for token in filename_tokens:
            clauses.append("LOWER(filename) LIKE %s")
            filename_filter_params.append(f"%{token}%")
        filename_filter_sql = " AND (" + " OR ".join(clauses) + ")"
    if document_ids:
        # Only ever the window's own texts: a named text is looked up there,
        # and the library's rows have no source_document_id to filter on.
        filename_filter_sql += " AND source_document_id = ANY(%s)"
        filename_filter_params.append([int(i) for i in document_ids])
        library_id = None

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
                course_rows = _fuse_rows(
                    [tuple(r) + ("course",) for r in cur.fetchall()],
                    [tuple(r) + ("course",) for r in _instance_keyword_rows(
                        cur, query, embedding, role, instance_id, filename_filter_sql, filename_filter_params, top_k,
                        rare_terms,
                    )],
                )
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
                library_rows = _fuse_rows(
                    [tuple(r) + ("library",) for r in cur.fetchall()],
                    [tuple(r) + ("library",) for r in _library_keyword_rows(
                        cur, query, embedding, role, library_id, lib_filter, filename_filter_params, top_k,
                        rare_terms,
                    )],
                )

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
                rows = sorted(chosen, key=lambda r: -r[8])[:top_k]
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
                rows = _fuse_rows(
                    [tuple(r) for r in cur.fetchall()],
                    [tuple(r) + ("course",) for r in _instance_keyword_rows(
                        cur, query, embedding, role, instance_id, filename_filter_sql, filename_filter_params, top_k,
                        rare_terms,
                    )],
                )[:top_k]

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
            "score": row[8],
            "keyword_hit": row[9],
            "rare_hit": bool(rare_terms) and contains_term(row[4], rare_terms),
        }
        for row in rows
    ]



def _fuse_rows(vector_rows: List[tuple], keyword_rows: List[tuple]) -> List[tuple]:
    """Window rows (filename, page, chunk_index, role, content, document_id,
    distance, origin), fused; each gains (score, keyword_hit) at the end."""
    keyword_keys = {(r[5], r[2]) for r in keyword_rows}
    return [
        tuple(row) + (score, (row[5], row[2]) in keyword_keys)
        for row, score in fuse_rankings(
            [((r[5], r[2]), r) for r in vector_rows],
            [((r[5], r[2]), r) for r in keyword_rows],
        )
    ]


def _instance_keyword_rows(
    cur, query, embedding, role, instance_id, filter_sql, filter_params, limit, rare_sink: List[str]
) -> List[tuple]:
    rows, very_rare = keyword_ranking(
        cur,
        query=query,
        select_cols=(
            "filename, page_start, chunk_index, chunk_role, content, source_document_id, (embedding <=> %s)"
        ),
        tsv="content_tsv",
        from_where=(
            "FROM bot_instance_chunks WHERE embedding IS NOT NULL AND chunk_role = %s AND instance_id = %s "
            + filter_sql
        ),
        params=[role, instance_id, *filter_params],
        embedding=embedding,
        limit=limit,
    )
    rare_sink.extend(t for t in very_rare if t not in rare_sink)
    return rows


def _library_keyword_rows(
    cur, query, embedding, role, library_id, filter_sql, filter_params, limit, rare_sink: List[str]
) -> List[tuple]:
    rows, very_rare = keyword_ranking(
        cur,
        query=query,
        select_cols=(
            "COALESCE(NULLIF(d.display_name, ''), d.filename), c.page_start, c.chunk_index, c.chunk_role, "
            "c.content, d.id, (c.embedding <=> %s)"
        ),
        tsv="c.content_tsv",
        from_where=(
            "FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE c.embedding IS NOT NULL AND c.chunk_role = %s AND d.course_id = %s "
            + filter_sql
        ),
        params=[role, library_id, *filter_params],
        embedding=embedding,
        limit=limit,
    )
    rare_sink.extend(t for t in very_rare if t not in rare_sink)
    return rows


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


# ---- a text named in the question -------------------------------------------
# "Hvad står der i Eskjær-teksten?" is a question about one text as a whole.
# Searching for it by meaning finds the pages that mention the author's name:
# tables of contents, colophons and other texts' reference lists. Instead the
# answer is given passages from the beginning, middle and end of the text.

# Shorter than this is a heading, a caption or a scrap of a page.
_MIN_PASSAGE_CHARS = 300


def spread_evenly(items: List[Any], count: int) -> List[Any]:
    """`count` items evenly across the list: beginning, middle and end."""
    if count <= 0:
        return []
    if count >= len(items):
        return list(items)
    return [items[int((i + 0.5) * len(items) / count)] for i in range(count)]


def course_documents(settings: Settings, course_id: int) -> List[Tuple[int, List[str]]]:
    """Each document of a course with the names it may be asked about by."""
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, filename, COALESCE(display_name, '') FROM documents WHERE course_id = ANY(%s)",
                (_course_ids(course_id),),
            )
            return [(int(r[0]), [str(r[1]), str(r[2])]) for r in cur.fetchall()]


def instance_documents(settings: Settings, instance_id: int) -> List[Tuple[int, List[str]]]:
    """The texts in a published window, from its own frozen copy."""
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_document_id, MIN(filename)
                FROM bot_instance_chunks
                WHERE instance_id = %s AND source_document_id IS NOT NULL
                GROUP BY source_document_id
                """,
                (instance_id,),
            )
            return [(int(r[0]), [str(r[1])]) for r in cur.fetchall()]


def instance_text_labels(settings: Settings, instance_id: int) -> Dict[str, str]:
    """Each text in a window by file name, with what identifies it: the
    reference when one is known, otherwise how the text opens. A file name
    alone does not say that "Phenomenology.pdf" is the Adams & van Manen
    entry a student cites."""
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (c.source_document_id)
                    c.filename, COALESCE(d.ref_authors, ''), COALESCE(d.ref_year, ''),
                    COALESCE(d.ref_title, ''), c.content
                FROM bot_instance_chunks c
                LEFT JOIN documents d ON d.id = c.source_document_id
                WHERE c.instance_id = %s AND c.source_document_id IS NOT NULL
                ORDER BY c.source_document_id, c.page_start NULLS LAST, c.chunk_index NULLS LAST
                """,
                (instance_id,),
            )
            rows = cur.fetchall()
    labels: Dict[str, str] = {}
    for filename, authors, year, title, content in rows:
        name = re.sub(r"^\d{8}-\d{6}-", "", str(filename))
        ref = " ".join(p for p in (str(authors).strip(), f"({year})" if str(year).strip() else "", str(title).strip()) if p)
        opening = " ".join(str(content or "").split())[:200]
        labels[name] = ref or (f'opens: "{opening}"' if opening else "")
    return labels


def _spread_rows(rows: List[Dict[str, Any]], document_ids: List[int], total: int) -> List[Dict[str, Any]]:
    by_doc: Dict[int, List[Dict[str, Any]]] = {}
    for row in rows:
        if len(str(row.get("content") or "").strip()) < _MIN_PASSAGE_CHARS:
            continue
        by_doc.setdefault(int(row["document_id"]), []).append(row)
    present = [d for d in document_ids if d in by_doc]
    if not present:
        return []
    share = max(1, total // len(present))
    picked: List[Dict[str, Any]] = []
    for doc_id in present:
        picked.extend(spread_evenly(by_doc[doc_id], share))
    return picked


def spread_document_chunks(
    settings: Settings, course_id: int, document_ids: List[int], total: int = 6
) -> List[Dict[str, Any]]:
    """Running-text passages spread across each named document, in page order."""
    if not document_ids:
        return []
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(NULLIF(d.display_name, ''), d.filename), d.path, d.id,
                       c.page_start, c.page_end, c.chunk_index, c.chunk_role, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.course_id = ANY(%s)
                  AND d.id = ANY(%s)
                  AND c.chunk_role = 'content'
                ORDER BY d.id, c.chunk_index
                """,
                (_course_ids(course_id), [int(i) for i in document_ids]),
            )
            rows = [
                {
                    "filename": r[0], "path": r[1], "document_id": r[2], "page_start": r[3],
                    "page_end": r[4], "chunk_index": r[5], "chunk_role": r[6], "content": r[7],
                    "distance": None,
                }
                for r in cur.fetchall()
            ]
    return _spread_rows(rows, [int(i) for i in document_ids], total)


def spread_instance_chunks(
    settings: Settings, instance_id: int, document_ids: List[int], total: int = 6
) -> List[Dict[str, Any]]:
    """The same for a published window's own copy of the texts."""
    if not document_ids:
        return []
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT filename, page_start, chunk_index, chunk_role, content, source_document_id
                FROM bot_instance_chunks
                WHERE instance_id = %s
                  AND source_document_id = ANY(%s)
                  AND chunk_role = 'content'
                ORDER BY source_document_id, chunk_index
                """,
                (instance_id, [int(i) for i in document_ids]),
            )
            rows = [
                {
                    "filename": r[0], "page_start": r[1], "chunk_index": r[2], "chunk_role": r[3],
                    "content": r[4], "document_id": r[5], "distance": None, "origin": "course",
                }
                for r in cur.fetchall()
            ]
    return _spread_rows(rows, [int(i) for i in document_ids], total)
