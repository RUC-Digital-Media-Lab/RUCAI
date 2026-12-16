"""Possible cuts in an interview: digital silence, a background that changes
and stays changed, an mp4 edit list -- and nothing on a clean recording."""

import json
import shutil
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from app import splice_check as sc

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
RATE = 16_000


def _speechlike(seconds: float, rng: np.random.Generator, floor_db: float = -55.0) -> np.ndarray:
    """Bursts of shaped noise at a syllable rate, words of 1-3 s with pauses
    between, over a steady room background."""
    n = int(seconds * RATE)
    x = rng.normal(0, 10 ** (floor_db / 20), n)
    t = 0.0
    while t < seconds - 1:
        word = rng.uniform(1.0, 3.0)
        a, b = int(t * RATE), int(min(seconds, t + word) * RATE)
        k = np.arange(b - a) / RATE
        env = np.clip(np.sin(2 * np.pi * 4 * k + rng.uniform(0, 6)), 0.15, 1) * np.hanning(b - a) ** 0.1
        voice = np.convolve(rng.normal(0, 1, b - a), np.ones(6) / 6, mode="same")
        x[a:b] += 0.1 * env * voice
        t += word + rng.uniform(0.4, 1.2)
    return x


def _write(path: Path, x: np.ndarray) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@needs_ffmpeg
def test_a_clean_recording_gives_nothing_to_listen_for(tmp_path):
    rng = np.random.default_rng(1)
    r = sc.analyse(_write(tmp_path / "clean.wav", _speechlike(60, rng)))
    assert r["candidates"] == [], r["candidates"]


@needs_ffmpeg
def test_inserted_digital_silence_is_found_where_it_is(tmp_path):
    rng = np.random.default_rng(2)
    x = np.concatenate((_speechlike(30, rng), np.zeros(int(0.3 * RATE)), _speechlike(30, rng)))
    r = sc.analyse(_write(tmp_path / "silence.wav", x))
    hits = [c for c in r["candidates"] if abs(c["t"] - 30) < 1]
    assert hits and hits[0]["strength"] == "tydeligt"
    assert any("død stilhed" in reason for reason in hits[0]["reasons"])


@needs_ffmpeg
def test_two_recordings_with_different_rooms_joined_are_found(tmp_path):
    rng = np.random.default_rng(3)
    x = np.concatenate((_speechlike(40, rng, floor_db=-60), _speechlike(40, rng, floor_db=-40)))
    r = sc.analyse(_write(tmp_path / "rooms.wav", x))
    hits = [c for c in r["candidates"] if abs(c["t"] - 40) < 3]
    assert hits, r["candidates"]
    assert any("Baggrundsstøjen" in reason for reason in hits[0]["reasons"])


def _box(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(body), kind) + body


def test_an_edit_list_with_several_pieces_is_read_from_an_mp4(tmp_path):
    hdlr = _box(b"hdlr", b"\0" * 4 + b"\0" * 4 + b"soun" + b"\0" * 12 + b"Sound\0")
    dhlr = _box(b"hdlr", b"\0" * 4 + b"dhlr" + b"url " + b"\0" * 12 + b"\0")
    # Three entries: two pieces of the recording and an empty edit (-1) between.
    entries = struct.pack(">IiI", 1000, 0, 0x10000) + struct.pack(">IiI", 500, -1, 0x10000) + struct.pack(">IiI", 1000, 9000, 0x10000)
    elst = _box(b"elst", b"\0" * 4 + struct.pack(">I", 3) + entries)
    trak = _box(b"trak", _box(b"edts", elst) + _box(b"mdia", hdlr + _box(b"minf", dhlr)))
    mvhd = _box(b"mvhd", b"\0" * 4 + struct.pack(">II", 3_800_000_000, 3_800_000_600) + b"\0" * 80)
    path = tmp_path / "klip.mov"
    path.write_bytes(_box(b"ftyp", b"qt  \0\0\0\0qt  ") + _box(b"moov", mvhd + trak) + _box(b"mdat", b"\0" * 64))
    boxes = sc.read_mp4_boxes(path)
    assert boxes["edit_lists"] == [{"track": "lyd", "pieces": 2}]
    assert boxes["created"] and boxes["modified"] and boxes["created"] != boxes["modified"]


def test_the_file_says_which_editor_made_it_and_never_where_it_was_recorded(tmp_path, monkeypatch):
    probe = {"format": {"format_name": "wav", "tags": {
        "software": "Adobe Premiere Pro 2025", "com.apple.quicktime.location.ISO6709": "+55.6+012.1/"}},
        "streams": [{"codec_type": "audio", "codec_name": "pcm_s16le"}]}
    monkeypatch.setattr(sc.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": json.dumps(probe)})())
    info = sc.probe_file(tmp_path / "x.wav")
    assert any(n["weight"] == "strong" and "Premiere" in n["text"] for n in info["notes"])
    assert "+55.6" not in json.dumps(info), "the place of recording is personal data and is not kept"
