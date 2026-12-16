"""Zotero: a teacher's own reference library, read through Zotero's Web API.

The teacher gathers a course's texts in a Zotero collection and RUCAI takes
the collection as it is: each item's reference -- author, year, title -- comes
from Zotero, so RUCAI never has to guess it, and each PDF is fetched from
Zotero's file storage and read in like any upload.

Only what is synced to zotero.org can be fetched. A PDF kept as a linked file,
or synced through WebDAV, is on the teacher's own disk or server, which the
Web API cannot reach; such an item is listed, but without a PDF.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import httpx

API_BASE = "https://api.zotero.org"
HEADERS = {"Zotero-API-Version": "3"}
PAGE = 100
# Requests to Zotero at a time when looking up PDFs; Zotero asks clients to
# go easy, and answers too eager ones with 429.
PARALLEL = 6
# Enough for a course's reading list; a whole research library is not what
# an import is for, and every PDF costs GPU time the students share.
MAX_IMPORT = 50
MAX_PDF_BYTES = 150 * 1024 * 1024

_LIBRARY_RE = re.compile(r"^(users|groups)/\d{1,12}$")
_KEY_RE = re.compile(r"^[A-Z0-9]{8}$")


class ZoteroError(Exception):
    """Zotero said no, or could not be reached. The message is for the teacher."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def valid_library(library: str) -> bool:
    return bool(_LIBRARY_RE.match(library or ""))


def valid_key(key: str) -> bool:
    return bool(_KEY_RE.match(key or ""))


def sanitize_key(raw: str) -> str:
    # Pasted keys come with spaces or line breaks around them.
    return re.sub(r"\s+", "", raw or "")


def _client(api_key: str, timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(
        base_url=API_BASE,
        headers={**HEADERS, "Zotero-API-Key": api_key},
        timeout=timeout,
        follow_redirects=True,
    )


def _check(resp: httpx.Response) -> None:
    if resp.status_code in (401, 403):
        raise ZoteroError("Zotero afviste nøglen. Tjek, at den er rigtig og giver adgang til biblioteket.", 400)
    if resp.status_code == 404:
        raise ZoteroError("Zotero kender ikke den samling eller det bibliotek.", 404)
    if resp.status_code == 429:
        raise ZoteroError("Zotero beder os vente lidt. Prøv igen om et øjeblik.", 503)
    if resp.status_code >= 400:
        raise ZoteroError(f"Zotero svarede med fejl {resp.status_code}.")


def _get_all(client: httpx.Client, path: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Every page of a listing; Zotero hands out at most 100 at a time."""
    out: List[Dict[str, Any]] = []
    start = 0
    while True:
        try:
            resp = client.get(path, params={**(params or {}), "limit": PAGE, "start": start})
        except httpx.HTTPError as exc:
            raise ZoteroError("Kunne ikke få forbindelse til Zotero.") from exc
        _check(resp)
        page = resp.json()
        out.extend(page)
        total = int(resp.headers.get("Total-Results") or len(out))
        start += PAGE
        if not page or start >= total:
            return out


def verify_key(api_key: str) -> Dict[str, Any]:
    """Who the key belongs to, and whether it may read the files."""
    with _client(api_key) as client:
        try:
            resp = client.get("/keys/current")
        except httpx.HTTPError as exc:
            raise ZoteroError("Kunne ikke få forbindelse til Zotero.") from exc
        if resp.status_code in (403, 404):
            raise ZoteroError("Zotero kender ikke den nøgle. Tjek, at du har kopieret hele nøglen.", 400)
        _check(resp)
        data = resp.json()
    user_access = (data.get("access") or {}).get("user") or {}
    if not user_access.get("library"):
        raise ZoteroError("Nøglen giver ikke adgang til dit bibliotek. Sæt flueben ved »Allow library access«.", 400)
    return {
        "user_id": str(data.get("userID") or ""),
        "username": str(data.get("username") or ""),
        "files": bool(user_access.get("files")),
    }


def list_libraries(api_key: str, user_id: str, username: str) -> List[Dict[str, str]]:
    """The teacher's own library first, then the groups the key can read."""
    libraries = [{"id": f"users/{user_id}", "name": "Mit Zotero-bibliotek", "kind": "user"}]
    with _client(api_key) as client:
        try:
            groups = _get_all(client, f"/users/{user_id}/groups")
        except ZoteroError:
            # A key without group access is still a key; the own library works.
            groups = []
    for g in groups:
        name = str(((g.get("data") or {}).get("name")) or g.get("id"))
        libraries.append({"id": f"groups/{g.get('id')}", "name": name, "kind": "group"})
    return libraries


def list_collections(api_key: str, library: str) -> List[Dict[str, Any]]:
    """Collections as a tree read top-down: each one after its parent."""
    with _client(api_key) as client:
        raw = _get_all(client, f"/{library}/collections")
    nodes = {}
    for c in raw:
        data = c.get("data") or {}
        nodes[str(c.get("key"))] = {
            "key": str(c.get("key")),
            "name": str(data.get("name") or ""),
            "parent": str(data.get("parentCollection") or "") or None,
            "items": int((c.get("meta") or {}).get("numItems") or 0),
        }
    children: Dict[Optional[str], List[Dict[str, Any]]] = {}
    for node in nodes.values():
        parent = node["parent"] if node["parent"] in nodes else None
        children.setdefault(parent, []).append(node)
    ordered: List[Dict[str, Any]] = []

    def walk(parent: Optional[str], depth: int) -> None:
        for node in sorted(children.get(parent, []), key=lambda n: n["name"].lower()):
            ordered.append({**node, "depth": depth})
            walk(node["key"], depth + 1)

    walk(None, 0)
    # A course collection often holds nothing itself, only its weeks: count
    # what fetching it would bring, subcollections included.
    for node in ordered:
        node["subcollections"] = descendants(ordered, node["key"])
        node["total"] = node["items"] + sum(nodes[k]["items"] for k in node["subcollections"])
    return ordered


def descendants(collections: List[Dict[str, Any]], key: str) -> List[str]:
    out: List[str] = []
    frontier = [key]
    while frontier:
        parent = frontier.pop()
        kids = [c["key"] for c in collections if c.get("parent") == parent]
        out.extend(kids)
        frontier.extend(kids)
    return out


def format_authors(creators: List[Dict[str, Any]]) -> str:
    """'Lastname, F. & Lastname, F.' -- the form the library already uses.
    Editors stand in only when a text has no authors."""
    people = [c for c in creators if c.get("creatorType") == "author"]
    if not people:
        people = [c for c in creators if c.get("creatorType") == "editor"]
    names = []
    for c in people:
        if c.get("name"):
            names.append(str(c["name"]).strip())
            continue
        last = str(c.get("lastName") or "").strip()
        initials = " ".join(f"{part[0]}." for part in re.split(r"[\s\-]+", str(c.get("firstName") or "").strip()) if part)
        names.append(f"{last}, {initials}" if initials else last)
    return " & ".join(n for n in names if n)[:300]


def year_of(date: str) -> str:
    match = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", str(date or ""))
    return match.group(1) if match else ""


def _is_pdf_file(data: Dict[str, Any]) -> bool:
    # A linked file lives on the teacher's own disk; Zotero has no copy of it.
    return (
        data.get("itemType") == "attachment"
        and data.get("contentType") == "application/pdf"
        and data.get("linkMode") in ("imported_file", "imported_url")
    )


def _pdf_of(client: httpx.Client, library: str, item: Dict[str, Any]) -> Optional[Dict[str, str]]:
    data = item.get("data") or {}
    if data.get("itemType") == "attachment":
        # A PDF dropped straight into a collection, with no parent item.
        return {"key": str(item.get("key")), "filename": str(data.get("filename") or "")} if _is_pdf_file(data) else None
    if not int((item.get("meta") or {}).get("numChildren") or 0):
        return None
    children = _get_all(client, f"/{library}/items/{item.get('key')}/children")
    for child in children:
        cdata = child.get("data") or {}
        if _is_pdf_file(cdata):
            return {"key": str(child.get("key")), "filename": str(cdata.get("filename") or "")}
    return None


def collection_items(
    api_key: str, library: str, collection_key: str, subcollections: Optional[List[Dict[str, str]]] = None
) -> List[Dict[str, Any]]:
    """The collection's texts, and its subcollections', each with its
    reference and its PDF, if Zotero has one. Notes are not texts and are
    left out; a text in two of the subcollections comes once."""
    with _client(api_key) as client:
        sources = [(collection_key, "")] + [(c["key"], c["name"]) for c in (subcollections or [])]
        seen = set()
        found = []
        for source_key, source_name in sources:
            for item in _get_all(client, f"/{library}/collections/{source_key}/items/top"):
                if item.get("key") not in seen:
                    seen.add(item.get("key"))
                    found.append((item, source_name))
        # Finding each text's PDF is a request of its own; one after the
        # other, a collection of forty took most of a minute to open.
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            items = list(pool.map(lambda pair: _item_entry(client, library, pair[0], pair[1]), found))
    return [i for i in items if i is not None]


def _item_entry(client: httpx.Client, library: str, item: Dict[str, Any], collection_name: str) -> Optional[Dict[str, Any]]:
    data = item.get("data") or {}
    if data.get("itemType") in ("note", "annotation"):
        return None
    pdf = _pdf_of(client, library, item)
    title = str(data.get("title") or "").strip()
    if data.get("itemType") == "attachment" and pdf:
        # A standalone PDF's title is usually its file name.
        title = re.sub(r"\.pdf$", "", title, flags=re.I)
    return {
        "key": str(item.get("key")),
        "title": title[:300],
        "authors": format_authors(data.get("creators") or []),
        "year": year_of(data.get("date") or ""),
        "item_type": str(data.get("itemType") or ""),
        "collection": collection_name,
        "pdf": pdf,
    }


def download_pdf(api_key: str, library: str, attachment_key: str, target) -> int:
    """Streams the PDF to `target`; returns its size."""
    size = 0
    with _client(api_key, timeout=120.0) as client:
        try:
            with client.stream("GET", f"/{library}/items/{attachment_key}/file") as resp:
                if resp.status_code == 404:
                    raise ZoteroError("PDF'en ligger ikke i Zoteros lager. Er filen synkroniseret til zotero.org?", 404)
                _check(resp)
                with open(target, "wb") as f:
                    for chunk in resp.iter_bytes(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_PDF_BYTES:
                            raise ZoteroError("PDF'en er for stor (over 150 MB).", 413)
                        f.write(chunk)
        except httpx.HTTPError as exc:
            raise ZoteroError("Kunne ikke hente PDF'en fra Zotero.") from exc
    with open(target, "rb") as f:
        if f.read(5) != b"%PDF-":
            raise ZoteroError("Det, Zotero sendte, er ikke en PDF.", 422)
    return size


def safe_filename(item: Dict[str, Any]) -> str:
    """A readable file name: the attachment's own, or the reference."""
    pdf = item.get("pdf") or {}
    name = str(pdf.get("filename") or "").strip()
    if not name:
        head = " ".join(x for x in (item.get("authors", "").split(",")[0], f"({item['year']})" if item.get("year") else "") if x)
        name = f"{head} {item.get('title') or item.get('key')}".strip()
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()[:150] or str(item.get("key"))
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name
