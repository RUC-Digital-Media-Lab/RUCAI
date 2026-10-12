#!/bin/bash
# Separate environment for the interview test: transcription (hviske-v5.3,
# syv.ai, CC BY-NC 4.0) and speaker separation (SpeechBrain). Kept apart
# from RUCAI's own venv so nothing here can break rucai.dk.
#
# Usage on the server:  bash tools/asr/setup_asr_env.sh   (installs into ~/rucai-asr)
set -e
ASR_HOME="${ASR_HOME:-$HOME/rucai-asr}"
mkdir -p "$ASR_HOME"
cd "$ASR_HOME"
export PATH="$HOME/.local/bin:$PATH"

echo "== venv"
uv venv .venv --python 3.10

echo "== torch (CUDA 13, same build as RUCAI's own venv)"
uv pip install --python .venv/bin/python "torch==2.11.0" "torchaudio==2.11.0" \
  --index-url https://download.pytorch.org/whl/cu130

echo "== transcription and speaker packages"
uv pip install --python .venv/bin/python "transformers==4.57.6" accelerate speechbrain soundfile huggingface_hub librosa sentencepiece

echo "== models"
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

# hviske-v5.3 runs its own code: pinned to the revision that was read
# (keep in step with ASR_REVISION in transcribe.py).
for repo, revision in (("syvai/hviske-v5.3", "5d1a09822018702dc51d763e3a867b62d26b3501"),
                       ("speechbrain/spkrec-ecapa-voxceleb", None)):
    path = snapshot_download(repo, revision=revision)
    print("downloaded", repo, "->", path)
PY

echo "== check"
.venv/bin/python -c "import torch, torchaudio, transformers, speechbrain; print(torch.__version__, torch.cuda.is_available(), torchaudio.__version__, transformers.__version__, speechbrain.__version__)"
echo SETUP-DONE
