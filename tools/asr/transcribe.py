"""Transcribe a Danish recording and tell its speakers apart.

Runs in the separate ASR environment (~/rucai-asr/.venv), never inside the
RUCAI API process:

    python transcribe.py --audio interview.mp3 --out transcript.json [--speakers 3]
    python transcribe.py --audio interview.mp3 --out transcript.json --rediarize --speakers 5

--rediarize keeps the transcribed pieces in the existing transcript and only
tells the speakers apart again, with a new number of speakers: seconds, not
minutes, so a user can try 0, 4 and 6 and keep the best.

Transcription is syv.ai's hviske-v5.3 (a Conformer model fine-tuned on
Danish read-aloud and conversational speech; CC BY-NC 4.0, for non-commercial
use only). On a samråd excerpt it got names and terms right that CoRal's Røst
v3 missed ("Midt- og Vestjyllands politi", "i Folketinget om politiets"),
and unlike hviske-v6 it does not smooth the talk out, so quotes stay word for
word -- "øh" included. It gives no timestamps, so the audio is first cut at
pauses into pieces of at most ~20 seconds; each piece is transcribed on its
own and keeps its start and end time.

The model runs code from its own repository (trust_remote_code). It is pinned
to the revision whose code was read before it was put to use; a new revision
must be read the same way before ASR_REVISION is moved.

A pause is not always where the speaker changes: a chair hands over with
"…resten skriftligt, Ellen Trane" and the member starts at once. So before
transcribing, each piece is also cut where the voice just before a point
differs clearly from the voice just after it.

Speakers are told apart with SpeechBrain's ECAPA voice embeddings and
clustering: it finds that two pieces are the same voice, not who the person
is. Labels are "Taler 1", "Taler 2", ... for the user to rename.

Progress is printed as "PROGRESS <0-100> <text>" lines for the job runner.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ASR_MODEL = "syvai/hviske-v5.3"
ASR_REVISION = "5d1a09822018702dc51d763e3a867b62d26b3501"
SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
SAMPLE_RATE = 16000
FRAME = 0.03  # seconds per energy frame

# Speaker changes inside a piece. Two seconds of voice on either side of a
# point are compared every quarter second; a clear peak is then checked with
# up to five seconds on each side. Under 2.5 s on a side, a voice says too
# little: in the samråd test, cuts with 1-1.5 s on a side fell mid-sentence,
# while the two real changes (chair to member, minister to chair) stood out.
CHANGE_WINDOW = 2.0
CHANGE_HOP = 0.25
CHANGE_PEAK = 0.7
CHANGE_CONFIRM = 0.6
CHANGE_MIN_SIDE = 2.5


def progress(pct: int, text: str) -> None:
    print(f"PROGRESS {pct} {text}", flush=True)


def to_wav(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
        check=True,
    )


def speech_regions(audio, sr: int, max_len: float = 20.0) -> list[tuple[float, float]]:
    """Where there is speech, cut at pauses into pieces of at most max_len.

    Short pieces are also what the speaker model needs: one piece, as far as
    possible, one voice."""
    import numpy as np

    hop = int(FRAME * sr)
    frames = len(audio) // hop
    if frames == 0:
        return []
    usable = audio[: frames * hop].reshape(frames, hop)
    db = 20 * np.log10(np.sqrt(np.mean(usable ** 2, axis=1)) + 1e-6)
    floor = np.percentile(db, 10)
    speech = db > max(floor + 10.0, -55.0)

    # Gaps under 0.3 s are breaths inside a sentence, not pauses.
    short_gap = int(0.3 / FRAME)
    i = 0
    while i < frames:
        if speech[i]:
            i += 1
            continue
        j = i
        while j < frames and not speech[j]:
            j += 1
        if i > 0 and j < frames and j - i < short_gap:
            speech[i:j] = True
        i = j

    regions: list[list[int]] = []
    i = 0
    while i < frames:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < frames and speech[j]:
            j += 1
        regions.append([i, j])
        i = j

    # Pieces apart by less than 0.6 s are joined while they stay short.
    limit = int(max_len / FRAME)
    merged: list[list[int]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < int(0.6 / FRAME) and r[1] - merged[-1][0] <= limit:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))

    # A stretch longer than max_len without a pause is cut where it is quietest.
    pieces: list[tuple[int, int]] = []
    for start, end in merged:
        while end - start > limit:
            lo, hi = start + int(limit * 0.6), start + limit
            cut = lo + int(np.argmin(db[lo:hi]))
            pieces.append((start, cut))
            start = cut
        pieces.append((start, end))

    total = len(audio) / sr
    pad = 0.15
    return [
        (max(0.0, s * FRAME - pad), min(total, e * FRAME + pad))
        for s, e in pieces
        if (e - s) * FRAME >= 0.4
    ]


def load_encoder():
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return EncoderClassifier.from_hparams(source=SPEAKER_MODEL, run_opts={"device": device}), device


def _embed(encoder, device, clips: list) -> "np.ndarray":
    """Unit-length voice vectors, one per clip."""
    import numpy as np
    import torch

    out = []
    for clip in clips:
        with torch.no_grad():
            v = encoder.encode_batch(torch.from_numpy(clip).unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(out) if out else np.zeros((0, 192), dtype="float32")


def _embed_same_length(encoder, device, clips: list, batch: int = 64) -> "np.ndarray":
    import numpy as np
    import torch

    out = []
    for k in range(0, len(clips), batch):
        with torch.no_grad():
            v = encoder.encode_batch(torch.from_numpy(np.stack(clips[k:k + batch])).to(device)).squeeze(1).detach().cpu().numpy()
        out.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(out) if out else np.zeros((0, 192), dtype="float32")


def _quietest(audio, sr: int, t: float, reach: float = 0.15) -> float:
    """The quietest moment near t, so a cut falls between words."""
    import numpy as np

    hop = int(FRAME * sr)
    lo, hi = max(0, int((t - reach) * sr)), min(len(audio), int((t + reach) * sr))
    frames = (hi - lo) // hop
    if frames < 2:
        return t
    rms = np.sqrt(np.mean(audio[lo:lo + frames * hop].reshape(frames, hop) ** 2, axis=1))
    return (lo + int(np.argmin(rms)) * hop + hop / 2) / sr


def split_piece(audio, sr: int, a: float, b: float, encoder, device) -> list[tuple[float, float]]:
    """The piece, cut where the speaker changes inside it."""
    import numpy as np

    if b - a < 2 * CHANGE_MIN_SIDE:
        return [(a, b)]
    width = int(CHANGE_WINDOW * sr)
    ends = np.arange(a + CHANGE_WINDOW, b + 1e-6, CHANGE_HOP)
    clips = [audio[int((e - CHANGE_WINDOW) * sr):int((e - CHANGE_WINDOW) * sr) + width] for e in ends]
    clips = [c for c in clips if len(c) == width]
    vecs = _embed_same_length(encoder, device, clips)
    k = int(round(CHANGE_WINDOW / CHANGE_HOP))
    # At ends[i]: the two seconds before it against the two seconds after.
    scores = [(float(ends[i]), float(1 - vecs[i] @ vecs[i + k])) for i in range(len(vecs) - k)]
    cuts: list[float] = []
    for i, (t, d) in enumerate(scores):
        start = cuts[-1] if cuts else a
        if d < CHANGE_PEAK or t - start < CHANGE_MIN_SIDE or b - t < CHANGE_MIN_SIDE:
            continue
        if d < max(s for _, s in scores[max(0, i - 4):i + 5]):
            continue
        left, right = audio[int(max(start, t - 5.0) * sr):int(t * sr)], audio[int(t * sr):int(min(b, t + 5.0) * sr)]
        pair = _embed(encoder, device, [left, right])
        if float(1 - pair[0] @ pair[1]) >= CHANGE_CONFIRM:
            cuts.append(_quietest(audio, sr, t))
    bounds = [a] + cuts + [b]
    return [(round(bounds[j], 2), round(bounds[j + 1], 2)) for j in range(len(bounds) - 1)]


def transcribe(audio, sr: int, regions: list[tuple[float, float]], batch_size: int) -> list[dict]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    use_gpu = torch.cuda.is_available()
    processor = AutoProcessor.from_pretrained(ASR_MODEL, revision=ASR_REVISION, trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        ASR_MODEL, revision=ASR_REVISION, trust_remote_code=True,
        dtype=torch.bfloat16 if use_gpu else torch.float32,
    ).to("cuda" if use_gpu else "cpu").eval()
    clips = [audio[int(a * sr):int(b * sr)] for a, b in regions]
    segments: list[dict] = []
    step = max(1, batch_size * 4)
    for k in range(0, len(clips), step):
        texts = model.transcribe(
            processor=processor, language="da", audio_arrays=clips[k:k + step],
            sample_rates=[sr] * len(clips[k:k + step]), punctuation=True, batch_size=batch_size,
        )
        for (a, b), text in zip(regions[k:k + step], texts):
            text = (text or "").strip()
            if text:
                segments.append({"start": round(a, 2), "end": round(b, 2), "text": text})
        progress(8 + int(65 * min(len(clips), k + step) / max(1, len(clips))), "Transskriberer")
    del model, processor
    if use_gpu:
        torch.cuda.empty_cache()
    return segments


def assign_speakers(audio, sr: int, segments: list[dict], n_speakers: int | None, encoder=None, device=None) -> list[dict]:
    """Group the pieces by voice.

    Only pieces of at least 2.5 seconds decide what the voices are: a "Ja", a
    chair's "værsgo" or an "Altså … æh" says too little about a voice, and in
    an 80-minute samråd such scraps became speakers of their own (22 where
    there were about six). The short pieces are then given the voice they are closest
    to, and the shortest of all their neighbour's."""
    import numpy as np
    import torch
    from scipy.cluster.hierarchy import fcluster, linkage

    if encoder is None:
        encoder, device = load_encoder()

    vectors: dict[int, "np.ndarray"] = {}
    for i, seg in enumerate(segments):
        piece = audio[int(seg["start"] * sr):int(seg["end"] * sr)]
        if len(piece) < int(0.8 * sr):
            continue
        with torch.no_grad():
            emb = encoder.encode_batch(torch.from_numpy(piece).unsqueeze(0).to(device))
        vec = emb.squeeze().detach().cpu().numpy()
        vectors[i] = vec / (np.linalg.norm(vec) + 1e-9)

    long_ids = [i for i in vectors if segments[i]["end"] - segments[i]["start"] >= CHANGE_MIN_SIDE]
    if len(long_ids) < 2:
        long_ids = list(vectors)

    labels: dict[int, int] = {}
    if len(long_ids) == 1:
        labels[long_ids[0]] = 1
    elif long_ids:
        tree = linkage(np.stack([vectors[i] for i in long_ids]), method="average", metric="cosine")
        if n_speakers:
            clusters = fcluster(tree, t=n_speakers, criterion="maxclust")
        else:
            # Voices further apart than this count as different people.
            clusters = fcluster(tree, t=0.55, criterion="distance")
        for idx, c in zip(long_ids, clusters):
            labels[idx] = int(c)
        # Without a given number, a "voice" heard for under three seconds in
        # all is folded into the nearest real one. Not more: in the samråd
        # example the chair speaks 3.8 s in the pieces that decide, and was
        # folded into the member when the limit was four.
        if not n_speakers:
            seconds: dict[int, float] = {}
            for idx, c in labels.items():
                seconds[c] = seconds.get(c, 0.0) + segments[idx]["end"] - segments[idx]["start"]
            keep = [c for c, s in seconds.items() if s >= 3.0] or list(seconds)
            centroids = {c: np.mean([vectors[i] for i, l in labels.items() if l == c], axis=0) for c in keep}
            for idx, c in list(labels.items()):
                if c not in keep:
                    labels[idx] = max(keep, key=lambda k: float(np.dot(vectors[idx], centroids[k])))

    # Short pieces: the voice they are closest to.
    if labels:
        clusters = sorted(set(labels.values()))
        centroids = {c: np.mean([vectors[i] for i, l in labels.items() if l == c], axis=0) for c in clusters}
        for idx, vec in vectors.items():
            if idx not in labels:
                labels[idx] = max(clusters, key=lambda k: float(np.dot(vec, centroids[k])))

    # Number speakers in order of first appearance; the shortest scraps take
    # their neighbour's.
    order: dict[int, int] = {}
    last = None
    for i, seg in enumerate(segments):
        c = labels.get(i, last)
        if c is None:
            c = next((labels[j] for j in range(i, len(segments)) if j in labels), 1)
        if c not in order:
            order[c] = len(order) + 1
        seg["speaker"] = f"Taler {order[c]}"
        last = c
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return segments


def merge_turns(segments: list[dict]) -> list[dict]:
    """Consecutive pieces by the same voice become one turn."""
    turns: list[dict] = []
    for seg in segments:
        if turns and turns[-1]["speaker"] == seg["speaker"] and seg["start"] - turns[-1]["end"] < 2.0:
            turns[-1]["end"] = seg["end"]
            turns[-1]["text"] = (turns[-1]["text"] + " " + seg["text"]).strip()
        else:
            turns.append(dict(seg))
    return turns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--speakers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rediarize", action="store_true")
    args = parser.parse_args()

    import soundfile as sf

    if args.rediarize:
        return rediarize(args)

    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        progress(2, "Konverterer lyden")
        to_wav(Path(args.audio), wav)
        audio, sr = sf.read(str(wav), dtype="float32")
    duration = len(audio) / sr

    progress(4, "Finder pauserne")
    regions = speech_regions(audio, sr)
    progress(6, "Finder talerskift")
    t0 = time.time()
    encoder, device = load_encoder()
    regions = [r for a, b in regions for r in split_piece(audio, sr, a, b, encoder, device)]
    change_seconds = time.time() - t0
    progress(8, "Transskriberer")
    t0 = time.time()
    try:
        segments = transcribe(audio, sr, regions, args.batch_size)
    except RuntimeError as exc:
        # The graphics card is shared with the chat model; with too little
        # memory free, one piece at a time still works.
        if "out of memory" not in str(exc).lower():
            raise
        progress(8, "Transskriberer (et stykke ad gangen)")
        segments = transcribe(audio, sr, regions, 1)
    asr_seconds = time.time() - t0

    progress(75, "Skelner talerne")
    t0 = time.time()
    segments = assign_speakers(audio, sr, segments, args.speakers or None, encoder, device)
    speaker_seconds = time.time() - t0 + change_seconds
    turns = merge_turns(segments)

    speakers = sorted({t["speaker"] for t in turns}, key=lambda s: int(s.split()[-1]))
    result = {
        "duration_seconds": round(duration, 1),
        "asr_model": ASR_MODEL,
        "speaker_model": SPEAKER_MODEL,
        "speakers": {s: s for s in speakers},
        "pieces": len(segments),
        # Kept so the speakers can be told apart again without transcribing.
        "segments": [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segments],
        "turns": turns,
        "timing": {
            "transcription_seconds": round(asr_seconds, 1),
            "speaker_seconds": round(speaker_seconds, 1),
            "total_seconds": round(time.time() - started, 1),
        },
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(100, "Færdig")
    return 0


def rediarize(args) -> int:
    import soundfile as sf

    started = time.time()
    data = json.loads(Path(args.out).read_text(encoding="utf-8"))
    # Transcripts from before the pieces were kept fall back to their turns.
    pieces = data.get("segments") or [
        {"start": t["start"], "end": t["end"], "text": t["text"]} for t in data.get("turns") or []
    ]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        progress(10, "Konverterer lyden")
        to_wav(Path(args.audio), wav)
        audio, sr = sf.read(str(wav), dtype="float32")
    progress(20, "Finder talerskift")
    encoder, device = load_encoder()
    kept: list[dict] = []
    fresh: list[tuple[float, float]] = []
    for p in pieces:
        parts = split_piece(audio, sr, p["start"], p["end"], encoder, device)
        if len(parts) == 1:
            kept.append(dict(p))
        else:
            fresh.extend(parts)
    # Only the pieces cut in two are transcribed again.
    if fresh:
        progress(30, f"Transskriberer {len(fresh)} delte stykker igen")
        try:
            kept += transcribe(audio, sr, fresh, args.batch_size)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            kept += transcribe(audio, sr, fresh, 1)
    pieces = sorted(kept, key=lambda p: p["start"])
    progress(80, "Skelner talerne")
    segments = assign_speakers(audio, sr, [dict(p) for p in pieces], args.speakers or None, encoder, device)
    turns = merge_turns(segments)
    speakers = sorted({t["speaker"] for t in turns}, key=lambda s: int(s.split()[-1]))
    data["segments"] = [{"start": p["start"], "end": p["end"], "text": p["text"]} for p in pieces]
    data["turns"] = turns
    data["speakers"] = {s: s for s in speakers}
    data.pop("answerer", None)
    data.pop("edited_at", None)
    timing = data.get("timing") or {}
    timing["speaker_seconds"] = round(time.time() - started, 1)
    data["timing"] = timing
    data["speakers_requested"] = args.speakers or 0
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(100, "Færdig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
