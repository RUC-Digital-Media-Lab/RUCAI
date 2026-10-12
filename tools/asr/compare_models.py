"""Transcribes the same pieces of a recording with several Danish models, for
reading side by side: Røst v3 (what RUCAI uses), hviske-v6 and hviske-v5.3.

    python compare_models.py --audio samraad.mp3 --transcript transcript.json --out compare.json

The pieces are the transcript's own "segments", so the models differ only in
the model. Each is loaded alone and freed before the next. The hviske models
run code from their own repositories (trust_remote_code): read it first.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transcribe import SAMPLE_RATE, to_wav  # noqa: E402


def free() -> None:
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def roest(clips: list) -> list[str]:
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model="CoRal-project/roest-v3-whisper-1.5b",
                   device=0, dtype=torch.float16, batch_size=4)
    outs = asr([{"raw": c, "sampling_rate": SAMPLE_RATE} for c in clips],
               generate_kwargs={"language": "danish", "task": "transcribe"})
    del asr
    return [(o.get("text") or "").strip() for o in outs]


def hviske_v6(clips: list) -> list[str]:
    from huggingface_hub import snapshot_download

    path = snapshot_download("syvai/hviske-v6")
    sys.path.insert(0, path)
    from processing_whisper_qwen import HviskeASR

    asr = HviskeASR.from_pretrained(path, device="cuda", dtype=torch.bfloat16)
    # Cased and punctuated, as a transcript for reading should be.
    texts = asr.transcribe([np.asarray(c, dtype=np.float32) for c in clips], batch_size=4, cased=True, punctuated=True)
    del asr
    return texts


def hviske_v53(clips: list) -> list[str]:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained("syvai/hviske-v5.3", trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        "syvai/hviske-v5.3", trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    texts = model.transcribe(processor=processor, language="da", audio_arrays=list(clips),
                             sample_rates=[SAMPLE_RATE] * len(clips), punctuation=True, batch_size=4)
    del model, processor
    return [t.strip() for t in texts]


MODELS = {"roest-v3-whisper-1.5b": roest, "hviske-v6": hviske_v6, "hviske-v5.3": hviske_v53}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    args = parser.parse_args()

    data = json.loads(Path(args.transcript).read_text(encoding="utf-8"))
    pieces = data["segments"]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        to_wav(Path(args.audio), wav)
        audio, sr = sf.read(str(wav), dtype="float32")
    clips = [audio[int(p["start"] * sr):int(p["end"] * sr)] for p in pieces]

    result = {"pieces": [{"start": p["start"], "end": p["end"]} for p in pieces], "models": {}}
    for name in args.models.split(","):
        started = time.time()
        texts = MODELS[name](clips)
        seconds = round(time.time() - started, 1)
        free()
        result["models"][name] = {"seconds": seconds, "texts": texts}
        print(f"{name}: {seconds} s", flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
