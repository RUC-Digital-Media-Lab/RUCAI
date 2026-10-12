"""Places in a recording where it may have been cut, for interviewtest.

A prototype, and a listening aid rather than a verdict: it points to moments
worth hearing again, and says why. Nothing here proves an edit -- a phone that
turns its own gain up, a door, a speaker moving away from the microphone all
look like one -- and a careful editor with crossfades and room tone leaves
little that can be measured.

Two kinds of evidence:

- The file: what ffprobe says made it (an editor, a converter, a phone), and
  in an mp4/mov whether it carries an edit list -- the player skipping parts
  of the recorded sound -- which is read straight from the boxes, since
  ffprobe does not show it. Place of recording is never kept.
- The sound: stretches of exact digital silence, which a microphone never
  produces; the background noise changing level or colour from one moment to
  the next; sound that stops dead instead of dying away; a lone click in a
  pause. Measured on mono 16 kHz, decoded by ffmpeg in blocks, so an hour
  never sits in memory.

Run it on the file as uploaded: a .mov is converted to mp3 for playing
afterwards, and both its metadata and its finer traces go with the original.
"""

from __future__ import annotations

import json
import struct
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RATE = 16_000
SUB = 80            # 5 ms: sound stopping dead, clicks
FRAME = 320         # 20 ms: background level and colour
FFT = 512
BANDS = 16
BLOCK_SECONDS = 30

# Exact digital silence: at most this many steps from zero, for this long.
ZERO_LEVEL = 1
ZERO_MIN_SECONDS = 0.04
# More stretches than this, and the file has been through a noise gate:
# silence then says nothing about cuts.
ZERO_GATED = 25

# Near silence: a lossy codec turns digital zero into a faint hiss, so also
# look for stretches far below the recording's own background.
HUSH_BELOW_DB = 20.0
HUSH_MAX_DBFS = -60.0
HUSH_MIN_SECONDS = 0.06
# Ignore what starts or ends this close to the file's own edges.
EDGE_SECONDS = 0.3

# Background: compare the pauses of WINDOW seconds before and after. A side
# with no real pause in it -- unbroken speech -- says nothing and is skipped.
WINDOW_SECONDS = 6.0
STEP_SECONDS = 0.5
PAUSE_RANGE_DB = 6.0
PAUSE_ABOVE_FLOOR_DB = 6.0
# Gaps between words hold the tail of the word before, not the room; only
# pauses this long (in 20 ms frames) measure the background.
MIN_PAUSE_RUN = 8
MIN_PAUSE_FRAMES = 8
LEVEL_STEP_DB = 10.0
COLOUR_STEP_DB = 7.0

# Sound stopping dead: this much louder than the background for 30 ms, then
# down at the background within 5 ms and staying there.
DEAD_STOP_LOUD_DB = 30.0
DEAD_STOP_DROP_DB = 25.0
DEAD_STOP_NEAR_DB = 8.0

# A click: one 5 ms frame this far above a quiet background on both sides.
CLICK_DB = 25.0
CLICK_QUIET_DB = 6.0

MERGE_SECONDS = 1.5
MAX_CANDIDATES = 12


# ---- the file -------------------------------------------------------------------

EDITORS = (
    "final cut", "premiere", "after effects", "imovie", "davinci", "resolve", "audition", "audacity",
    "reaper", "garageband", "logic pro", "pro tools", "capcut", "shotcut", "kdenlive", "vegas", "camtasia",
    "descript", "hindenburg", "adobe", "lumafusion", "clipchamp", "filmora", "openshot",
)
CONVERTERS = ("lavf", "lavc", "ffmpeg", "handbrake", "videoproc", "cloudconvert", "convertio")
# Tags worth showing. Location (com.apple.quicktime.location.ISO6709 and the
# like) is personal data and has no bearing on cuts, so it is never read out.
KEPT_TAGS = (
    "encoder", "encoded_by", "software", "creation_time", "major_brand",
    "com.apple.quicktime.software", "com.apple.quicktime.make", "com.apple.quicktime.model",
    "com.apple.quicktime.creationdate", "com.android.version", "com.android.manufacturer",
    "com.android.model", "handler_name", "vendor_id", "comment",
)


def probe_file(path: Path) -> Dict[str, Any]:
    """What the file says about where it has been. Never raises."""
    info: Dict[str, Any] = {"filename_suffix": path.suffix.lower(), "notes": []}
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        data = json.loads(out.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        data = {}
    fmt = data.get("format") or {}
    info["format"] = fmt.get("format_long_name") or fmt.get("format_name") or ""
    tags: Dict[str, str] = {}
    for k, v in (fmt.get("tags") or {}).items():
        if k.lower() in KEPT_TAGS:
            tags[k.lower()] = str(v)[:200]
    streams = []
    for s in data.get("streams") or []:
        st = {"type": s.get("codec_type"), "codec": s.get("codec_name")}
        if s.get("codec_type") == "audio":
            st.update(sample_rate=s.get("sample_rate"), channels=s.get("channels"))
        for k, v in (s.get("tags") or {}).items():
            if k.lower() in ("handler_name", "encoder", "vendor_id"):
                st[k.lower()] = str(v)[:200]
        streams.append(st)
    info["tags"] = tags
    info["streams"] = streams

    if path.suffix.lower() in (".mov", ".mp4", ".m4a", ".m4v", ".3gp", ".3g2") or "mp4" in (fmt.get("format_name") or "") or "mov" in (fmt.get("format_name") or ""):
        try:
            info.update(read_mp4_boxes(path))
        except Exception:  # an odd file must not stop the rest
            pass

    texts = " | ".join([*tags.values(), *(str(v) for s in streams for k, v in s.items() if k in ("handler_name", "encoder"))]).lower()
    editors = sorted({e for e in EDITORS if e in texts})
    converters = sorted({c for c in CONVERTERS if c in texts})
    if editors:
        info["notes"].append(("strong", f"Filen er gemt af et redigeringsprogram ({', '.join(e.title() for e in editors)}). "
                                         "Den har altså været åbnet til redigering – men det siger ikke, om der er klippet, eller hvor."))
    if converters and not editors:
        info["notes"].append(("info", "Filen er lavet eller konverteret med ffmpeg (eller et program bygget på det). "
                                       "Det gør mange konverteringsprogrammer og -tjenester, så det siger ikke noget om klip."))
    make = tags.get("com.apple.quicktime.make") or tags.get("com.android.manufacturer")
    model = tags.get("com.apple.quicktime.model") or tags.get("com.android.model")
    if make or model:
        info["notes"].append(("info", f"Filen siger, at den er optaget på {' '.join(x for x in (make, model) if x)}."
                                       + ("" if editors or converters else " Der er ingen spor af andre programmer i metadata.")))
    edits = info.get("edit_lists") or []
    cut = [e for e in edits if e["pieces"] > 1]
    if cut:
        n = max(e["pieces"] for e in cut)
        info["notes"].append(("strong", f"Filen har en redigeringsliste med {n} stykker: Afspilleren springer dele af den optagede "
                                         "lyd eller video over. Sådan gemmer fx QuickTime og nogle telefoner en klippet optagelse uden at regne den om – "
                                         "det er et tydeligt tegn på, at der er klippet i den."))
    created, modified = info.get("created"), info.get("modified")
    if created and modified and modified != created:
        info["notes"].append(("info", f"Filen er oprettet {created} og sidst ændret {modified} (efter filens egne oplysninger)."))
    if len([s for s in streams if s.get("type") == "audio"]) > 1:
        info["notes"].append(("info", "Filen har mere end ét lydspor. Kun det første er transskriberet og analyseret."))
    if not info["notes"]:
        info["notes"].append(("info", "Metadata siger ikke noget om, hvordan filen er lavet."))
    info["notes"] = [{"weight": w, "text": t} for w, t in info["notes"]]
    return info


_CONTAINERS = {b"moov", b"trak", b"edts", b"mdia", b"minf", b"udta"}
_EPOCH_1904 = datetime(1904, 1, 1, tzinfo=timezone.utc)


def _boxes(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        header = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, pos + size
        pos += size


def _when(seconds: int) -> Optional[str]:
    if seconds <= 0:
        return None
    try:
        return (_EPOCH_1904 + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M")
    except OverflowError:
        return None


def read_mp4_boxes(path: Path) -> Dict[str, Any]:
    """Edit lists per track, and the movie's own creation and modification
    times, read from the boxes. mdat is skipped, never read."""
    result: Dict[str, Any] = {"edit_lists": []}
    size = path.stat().st_size
    with path.open("rb") as f:
        def walk(start: int, end: int, track: Dict[str, Any]) -> None:
            for kind, body, stop in _boxes(f, start, end):
                if kind == b"mvhd":
                    f.seek(body)
                    version = f.read(1)[0]
                    f.read(3)
                    if version == 1:
                        created, modified = struct.unpack(">QQ", f.read(16))
                    else:
                        created, modified = struct.unpack(">II", f.read(8))
                    result["created"], result["modified"] = _when(created), _when(modified)
                elif kind == b"trak":
                    t: Dict[str, Any] = {}
                    walk(body, stop, t)
                    if "pieces" in t:
                        result["edit_lists"].append({"track": t.get("handler", "?"), "pieces": t["pieces"]})
                elif kind == b"hdlr":
                    f.seek(body + 8)
                    handler = f.read(4).decode("latin-1", "replace")
                    # The media's own handler comes first; QuickTime adds a data
                    # handler ("url ", "alis") further in, which says nothing.
                    track.setdefault("handler", {"soun": "lyd", "vide": "video"}.get(handler, handler))
                elif kind == b"elst":
                    f.seek(body)
                    version = f.read(1)[0]
                    f.read(3)
                    count = struct.unpack(">I", f.read(4))[0]
                    entry = 20 if version == 1 else 12
                    pieces = 0
                    for _ in range(min(count, 10_000)):
                        raw = f.read(entry)
                        if len(raw) < entry:
                            break
                        media_time = struct.unpack(">q", raw[8:16])[0] if version == 1 else struct.unpack(">i", raw[4:8])[0]
                        if media_time != -1:  # -1 is an empty edit: a pause, not a piece of the recording
                            pieces += 1
                    track["pieces"] = pieces
                elif kind in _CONTAINERS:
                    walk(body, stop, track)
        walk(0, size, {})
    return result


# ---- the sound --------------------------------------------------------------------

def _band_edges() -> np.ndarray:
    freqs = np.geomspace(100, 7500, BANDS + 1)
    return np.clip(np.round(freqs / (RATE / FFT)).astype(int), 1, FFT // 2)


def _db(x: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(x, 1e-12))


def _decode(path: Path):
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    block = RATE * BLOCK_SECONDS * 2
    try:
        while True:
            raw = proc.stdout.read(block) if proc.stdout else b""
            if not raw:
                break
            yield np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2")
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait(timeout=60)


def measure(path: Path) -> Dict[str, Any]:
    """The per-frame measurements and the stretches of digital silence."""
    edges = _band_edges()
    window = np.hanning(FRAME)
    sub_db: List[np.ndarray] = []
    frame_db: List[np.ndarray] = []
    bands: List[np.ndarray] = []
    zeros: List[Tuple[float, float]] = []
    run_start: Optional[int] = None  # sample index where the current run of zeros began
    carry = np.zeros(0, dtype=np.int16)
    offset = 0  # samples handed to the frame analysis so far
    seen = 0    # samples decoded so far
    for chunk in _decode(path):
        # Digital silence, sample by sample, across block boundaries.
        quiet = np.abs(chunk.astype(np.int32)) <= ZERO_LEVEL
        if quiet.any() or run_start is not None:
            padded = np.concatenate(([False], quiet, [False])).astype(np.int8)
            diff = np.diff(padded)
            starts = list(np.flatnonzero(diff == 1))
            stops = list(np.flatnonzero(diff == -1))
            if run_start is not None:
                if quiet[0]:
                    starts[0] = run_start - seen
                else:
                    length = seen - run_start
                    if length >= ZERO_MIN_SECONDS * RATE:
                        zeros.append((run_start / RATE, length / RATE))
                run_start = None
            for a, b in zip(starts, stops):
                if b == len(quiet):  # runs to the end of the block: may go on
                    run_start = seen + a
                elif b - a >= ZERO_MIN_SECONDS * RATE:
                    zeros.append(((seen + a) / RATE, (b - a) / RATE))
        seen += len(chunk)

        x = np.concatenate((carry, chunk)).astype(np.float32) / 32768.0
        usable = len(x) // FRAME * FRAME
        carry = (x[usable:] * 32768.0).astype(np.int16)
        x = x[:usable]
        if not usable:
            continue
        subs = x.reshape(-1, SUB)
        sub_db.append(_db(np.mean(subs ** 2, axis=1)))
        frames = x.reshape(-1, FRAME)
        frame_db.append(_db(np.mean(frames ** 2, axis=1)))
        spec = np.abs(np.fft.rfft(frames * window, n=FFT, axis=1)) ** 2
        bands.append(np.stack([_db(spec[:, edges[i]:edges[i + 1]].mean(axis=1)) for i in range(BANDS)], axis=1))
        offset += usable
    if run_start is not None and seen - run_start >= ZERO_MIN_SECONDS * RATE:
        zeros.append((run_start / RATE, (seen - run_start) / RATE))
    return {
        "seconds": seen / RATE,
        "sub_db": np.concatenate(sub_db) if sub_db else np.zeros(0),
        "frame_db": np.concatenate(frame_db) if frame_db else np.zeros(0),
        "bands": np.concatenate(bands) if bands else np.zeros((0, BANDS)),
        "zeros": zeros,
    }


def _background(frame_db: np.ndarray) -> np.ndarray:
    """A running background level per 20 ms frame: the 10th percentile of the
    four seconds around it, sampled every half second and held."""
    n = len(frame_db)
    per = int(WINDOW_SECONDS * RATE / FRAME)
    step = int(STEP_SECONDS * RATE / FRAME)
    out = np.empty(n)
    for i in range(0, n, step):
        lo, hi = max(0, i - per // 2), min(n, i + per // 2)
        out[i:i + step] = np.percentile(frame_db[lo:hi], 10) if hi > lo else -120.0
    return out


def _long_runs(flags: np.ndarray, length: int) -> np.ndarray:
    """Only the stretches of True at least this long, without their first and
    last frame, which straddle the sound around them."""
    out = np.zeros(len(flags), dtype=bool)
    d = np.diff(np.concatenate(([0], flags.astype(np.int8), [0])))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a >= length:
            out[a + 1:b - 1] = True
    return out


def hushes(m: Dict[str, Any]) -> Tuple[List[Tuple[float, float, float]], np.ndarray]:
    """Stretches far quieter than the recording's own background, as
    (start, seconds, dB below background), and a mask of their frames."""
    frame_db = m["frame_db"]
    mask = np.zeros(len(frame_db), dtype=bool)
    if not len(frame_db):
        return [], mask
    audible = frame_db[frame_db > -75]
    background = float(np.percentile(audible, 10)) if len(audible) else -120.0
    limit = min(background - HUSH_BELOW_DB, HUSH_MAX_DBFS)
    flags = frame_db <= limit
    # A stray frame above the limit does not make two silences of one.
    d0 = np.diff(np.concatenate(([0], flags.astype(np.int8), [0])))
    for a, b in zip(np.flatnonzero(d0 == -1)[:-1], np.flatnonzero(d0 == 1)[1:]):
        if b - a <= 15:
            flags[a:b] = True
    low = np.concatenate(([False], flags, [False])).astype(np.int8)
    d = np.diff(low)
    out = []
    total = len(frame_db) * FRAME / RATE
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        start, length = a * FRAME / RATE, (b - a) * FRAME / RATE
        mask[a:b] = True
        if length >= HUSH_MIN_SECONDS and start >= EDGE_SECONDS and start + length <= total - EDGE_SECONDS:
            out.append((start, length, background - float(np.median(frame_db[a:b]))))
    return out, mask


def _pause_side(m: Dict[str, Any], skip: np.ndarray, lo: int, hi: int) -> Optional[Tuple[float, np.ndarray]]:
    """The background of one stretch -- level and colour of its real pauses --
    or None when it has too few pauses to say."""
    if lo < 0 or hi > len(m["frame_db"]):
        return None
    keep = ~skip[lo:hi]
    levels = m["frame_db"][lo:hi][keep]
    if len(levels) < (hi - lo) // 2:
        return None
    floor = np.percentile(levels, 5)
    if np.median(levels) - floor < PAUSE_RANGE_DB:
        return None
    q = _long_runs(levels <= floor + PAUSE_ABOVE_FLOOR_DB, MIN_PAUSE_RUN)
    if q.sum() < MIN_PAUSE_FRAMES:
        return None
    shape = m["bands"][lo:hi][keep][q].mean(axis=0)
    return float(np.median(levels[q])), shape - shape.mean()


def _lasts(m: Dict[str, Any], skip: np.ndarray, i: int, per: int, d_level: float, lb: float, la: float) -> bool:
    """A change of level between two recordings stays; the room drifting, or a
    speaker leaning in, comes back. Where the next stretch out on either side
    can be measured, it must lie on the same side of the step."""
    for lo, hi, near, other in ((i - 2 * per, i - per, lb, la), (i + per, i + 2 * per, la, lb)):
        side = _pause_side(m, skip, lo, hi)
        if side is None:
            continue
        if abs(side[0] - other) < 0.5 * abs(d_level) or (side[0] - other) * (near - other) < 0:
            return False
    return True


def background_changes(m: Dict[str, Any], skip: np.ndarray) -> List[Dict[str, Any]]:
    n = len(m["frame_db"])
    per = int(WINDOW_SECONDS * RATE / FRAME)
    step = int(STEP_SECONDS * RATE / FRAME)
    found = []
    for i in range(per, n - per, step):
        before, after = _pause_side(m, skip, i - per, i), _pause_side(m, skip, i, i + per)
        if before is None or after is None:
            continue
        (lb, sb), (la, sa) = before, after
        d_level = la - lb
        d_colour = float(np.mean(np.abs(sa - sb)))
        score = max(abs(d_level) / LEVEL_STEP_DB, d_colour / COLOUR_STEP_DB)
        if score >= 1 and (abs(d_level) < LEVEL_STEP_DB or _lasts(m, skip, i, per, d_level, lb, la)):
            found.append({"t": i * FRAME / RATE, "score": score, "level": d_level, "colour": d_colour})
    # Keep the strongest point of each stretch; one change shows up over several steps.
    found.sort(key=lambda c: -c["score"])
    kept: List[Dict[str, Any]] = []
    for c in found:
        if all(abs(c["t"] - k["t"]) > WINDOW_SECONDS for k in kept):
            kept.append(c)
    return kept


def dead_stops_and_clicks(m: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    sub_db = m["sub_db"]
    if not len(sub_db):
        return [], []
    bg = np.repeat(_background(m["frame_db"]), FRAME // SUB)[: len(sub_db)]
    if len(bg) < len(sub_db):
        bg = np.concatenate((bg, np.full(len(sub_db) - len(bg), bg[-1] if len(bg) else -120.0)))
    stops, clicks = [], []
    # Sound stopping dead.
    for k in np.flatnonzero(sub_db[:-1] - sub_db[1:] >= DEAD_STOP_DROP_DB):
        if k < 6 or k + 3 >= len(sub_db):
            continue
        if (sub_db[k - 5:k + 1] >= bg[k] + DEAD_STOP_LOUD_DB).all() and (sub_db[k + 1:k + 4] <= bg[k] + DEAD_STOP_NEAR_DB).all():
            stops.append((k + 1) * SUB / RATE)
    # A lone click in a pause.
    for k in np.flatnonzero(sub_db >= bg + CLICK_DB):
        if k < 4 or k + 5 >= len(sub_db):
            continue
        around = np.concatenate((sub_db[k - 4:k], sub_db[k + 1:k + 5]))
        if (around <= bg[k] + CLICK_QUIET_DB).all():
            clicks.append(k * SUB / RATE)
    return stops, clicks


def _clock(t: float) -> str:
    t = max(0, int(round(t)))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def analyse(path: Path) -> Dict[str, Any]:
    """Candidates, strongest first among the kept ones, then in time order."""
    m = measure(path)
    total = m["seconds"]
    notes: List[str] = []
    raw: List[Dict[str, Any]] = []

    zeros = [(t, d) for t, d in m["zeros"] if EDGE_SECONDS <= t and t + d <= total - EDGE_SECONDS]
    if len(zeros) > ZERO_GATED:
        notes.append(f"Optagelsen har {len(zeros)} stykker helt død stilhed. Det tyder på et støjfilter, der lukker lyden helt i pauserne – "
                     "så død stilhed siger ikke noget om klip i denne fil og er ikke markeret.")
    else:
        for t, d in zeros:
            raw.append({"t": t, "score": 2.0 + min(d, 2.0), "reason":
                        f"Helt død stilhed i {int(round(d * 1000))} ms. En mikrofon giver altid lidt baggrundsstøj, "
                        "så det ses typisk, hvor noget er skåret ud eller sat ind."})

    quiet, skip = hushes(m)
    if len(quiet) > ZERO_GATED:
        notes.append(f"Optagelsen har {len(quiet)} næsten helt stille stykker. Det tyder på et støjfilter, der lukker lyden i pauserne – "
                     "så de er ikke markeret.")
    else:
        for t, d, below in quiet:
            if any(abs(t - z) < MERGE_SECONDS for z, _ in zeros):
                continue  # the digital-zero check already has it, in words that fit better
            raw.append({"t": t, "score": 1.5 + min(d, 2.0) + min(below - HUSH_BELOW_DB, 20) / 20, "reason":
                        f"Næsten helt stille i {str(round(d, 1)).replace('.', ',')} s – {below:.0f} dB under optagelsens egen baggrundsstøj. "
                        "Et rum er aldrig så stille; det ligner et stykke indsat stilhed eller en overgang mellem to optagelser."
                        if d >= 0.2 else
                        f"Næsten helt stille i {int(round(d * 1000))} ms – {below:.0f} dB under optagelsens egen baggrundsstøj. "
                        "Det kan være en samling mellem to stykker lyd."})

    for c in background_changes(m, skip):
        bits = []
        if abs(c["level"]) >= LEVEL_STEP_DB * 0.75:
            bits.append(f"bliver {abs(c['level']):.0f} dB {'kraftigere' if c['level'] > 0 else 'svagere'}")
        if c["colour"] >= COLOUR_STEP_DB * 0.75:
            bits.append("skifter klang")
        raw.append({"t": c["t"], "score": c["score"], "reason":
                    f"Baggrundsstøjen {' og '.join(bits) or 'ændrer sig'} fra sekunderne før til sekunderne efter. "
                    "Det sker ved et klip mellem to steder i optagelsen – men også når telefonen selv skruer op eller ned, eller nogen flytter sig."})

    stops, clicks = dead_stops_and_clicks(m)
    for t in stops:
        raw.append({"t": t, "score": 1.2, "reason":
                    "Lyden stopper brat – fra fuld styrke til baggrundsstøj på 5 ms – i stedet for at dø ud. "
                    "Det kan være et klip midt i et ord eller en sætning."})
    for t in clicks:
        raw.append({"t": t, "score": 0.6, "reason": "Et kort klik i en pause – det kan være samlingen mellem to stykker lyd, men også en mund- eller bordlyd."})

    # One place, several reasons.
    raw.sort(key=lambda c: c["t"])
    merged: List[Dict[str, Any]] = []
    for c in raw:
        if merged and c["t"] - merged[-1]["t_last"] <= MERGE_SECONDS:
            g = merged[-1]
            g["t_last"] = c["t"]
            g["score"] += c["score"] * 0.5
            if c["reason"] not in g["reasons"]:
                g["reasons"].append(c["reason"])
            if c["score"] > g["top"]:
                g["t"], g["top"] = c["t"], c["score"]
        else:
            merged.append({"t": c["t"], "t_last": c["t"], "score": c["score"], "top": c["score"], "reasons": [c["reason"]]})
    # A click alone is too common to list; it only adds to another sign.
    merged = [g for g in merged if g["score"] >= 1.0]
    merged.sort(key=lambda g: -g["score"])
    shown = sorted(merged[:MAX_CANDIDATES], key=lambda g: g["t"])
    if len(merged) > MAX_CANDIDATES:
        notes.append(f"Der var {len(merged)} mulige steder; kun de {MAX_CANDIDATES} tydeligste vises.")
    return {
        "seconds": round(total, 1),
        "candidates": [
            {"t": round(g["t"], 2), "clock": _clock(g["t"]), "strength": "tydeligt" if g["score"] >= 2.0 else "svagt",
             "score": round(g["score"], 2), "reasons": g["reasons"]}
            for g in shown
        ],
        "notes": notes,
    }
