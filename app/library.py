"""Mit bibliotek: every text a teacher has uploaded, across their courses.

A text used in three courses is one entry here: the copies are recognised by
the file's content (SHA-256), and its reference -- author, year, title -- is
kept on all of them. Using a text in another course copies the document and
its passages, embeddings included, so nothing is read or embedded again.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


REF_RANK = {"teacher": 0, "zotero": 1, "ai": 2}


def file_sha256(path: str) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_key(doc: Dict[str, Any]) -> str:
    # A text whose file is gone cannot be compared; it stands alone.
    return str(doc.get("file_sha256") or f"doc:{doc['id']}")


def display_name(doc: Dict[str, Any]) -> str:
    name = str(doc.get("display_name") or doc.get("filename") or "")
    # Uploads are stored as "20261004-124947-name.pdf"; the stamp is ours.
    return re.sub(r"^\d{8}-\d{6}-", "", name)


def group_documents(docs: List[Dict[str, Any]], active_course_id: Optional[int]) -> List[Dict[str, Any]]:
    """One entry per text, newest first, with the courses it is used in."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for doc in docs:
        if int(doc.get("chunk_count") or 0) <= 0:
            continue
        groups.setdefault(group_key(doc), []).append(doc)
    texts = []
    for key, copies in groups.items():
        # The reference the teacher wrote wins, then Zotero's, then one RUCAI guessed.
        with_ref = sorted(
            (d for d in copies if d.get("ref_title") or d.get("ref_authors") or d.get("ref_year")),
            key=lambda d: REF_RANK.get(str(d.get("ref_source") or ""), len(REF_RANK)),
        )
        ref = with_ref[0] if with_ref else {}
        newest = max(copies, key=lambda d: str(d.get("created_at") or ""))
        courses: Dict[int, str] = {}
        for d in copies:
            # The teacher's own library holds a text; it is not a course using it.
            if d.get("course_kind") != "library":
                courses[int(d["course_id"])] = str(d.get("course_title") or "")
        texts.append(
            {
                "key": key,
                "document_id": int(newest["id"]),
                "document_ids": [int(d["id"]) for d in copies],
                "name": display_name(newest),
                "title": str(ref.get("ref_title") or ""),
                "authors": str(ref.get("ref_authors") or ""),
                "year": str(ref.get("ref_year") or ""),
                "ref_source": str(ref.get("ref_source") or ""),
                "zotero_keys": sorted({str(d["zotero_key"]) for d in copies if d.get("zotero_key")}),
                "courses": [{"id": cid, "title": title} for cid, title in courses.items()],
                "in_active_course": active_course_id is not None and int(active_course_id) in courses,
                "created_at": str(min(str(d.get("created_at") or "") for d in copies)),
                "chunk_count": int(newest.get("chunk_count") or 0),
            }
        )
    texts.sort(key=lambda t: t["created_at"], reverse=True)
    return texts


def copy_file_for_course(source_path: str, course_id: int, upload_root: Path) -> Path:
    """Each course keeps its own file, so deleting a text in one course never
    leaves another without the pages it shows students."""
    source = Path(source_path)
    target_dir = Path(upload_root) / f"course-{course_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    name = re.sub(r"^\d{8}-\d{6}-", "", source.name)
    target = target_dir / f"{stamp}-{name}"
    n = 1
    while target.exists():
        n += 1
        target = target_dir / f"{stamp}-{n}-{name}"
    if source.is_file():
        shutil.copy2(source, target)
    else:
        # The passages are what answers questions; a missing file only costs
        # the page view, so the text is still worth having.
        target.touch()
    return target


def reference_prompt(passages: List[str], language: str = "da", filename: str = "") -> str:
    opening = "\n\n".join(p.strip() for p in passages if p.strip())[:5000]
    # Teachers often name files "Madsen (2022) Statistik ... kap 6": a clue,
    # though the text itself is what counts.
    name = re.sub(r"\.(pdf|docx|pptx)$", "", filename, flags=re.I).strip()
    if language == "en":
        return (
            "Below is the opening of an academic text (title page and first passages).\n"
            "Find the text's title, its author or authors, and its year of publication.\n"
            "Reply with JSON only, in this form: "
            '{"title": "...", "authors": "Lastname, F. & Lastname, F.", "year": "2015"}\n'
            "Write an empty string for anything the text does not state. Do not guess.\n"
            + (f"The file is named: {name}. Use the name as a clue, but trust the text.\n" if name else "")
            + f"\n--- TEXT ---\n{opening}\n--- END ---"
        )
    return (
        "Herunder er begyndelsen af en faglig tekst (titelside og første afsnit).\n"
        "Find tekstens titel, dens forfatter eller forfattere og dens udgivelsesår.\n"
        "Svar kun med JSON i denne form: "
        '{"title": "...", "authors": "Efternavn, F. & Efternavn, F.", "year": "2015"}\n'
        "Skriv en tom streng for det, teksten ikke oplyser. Gæt ikke.\n"
        + (f"Filen hedder: {name}. Brug navnet som et fingerpeg, men stol på teksten.\n" if name else "")
        + f"\n--- TEKST ---\n{opening}\n--- SLUT ---"
    )


def parse_reference(answer: str) -> Dict[str, str]:
    """The model's JSON, read leniently: it may wrap it in prose or a fence."""
    match = re.search(r"\{.*\}", str(answer or ""), re.S)
    data: Dict[str, Any] = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except ValueError:
            data = {}
    year = str(data.get("year") or "").strip()
    year_match = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", year)
    return {
        "title": str(data.get("title") or "").strip()[:300],
        "authors": str(data.get("authors") or "").strip()[:300],
        # A year is four digits or nothing; "ukendt" or "n.d." is not one.
        "year": year_match.group(1) if year_match else "",
    }


def reference_line(text: Dict[str, Any]) -> str:
    """One line of a reading list: Author (Year). Title."""
    authors = text.get("authors") or ""
    year = text.get("year") or "u.å."
    title = text.get("title") or text.get("name") or ""
    head = f"{authors} ({year})." if authors else f"({year})."
    return f"{head} {title}".strip()
