#!/usr/bin/env bash
set -euo pipefail

# Setup AkaFox environment on a Linux GPU cluster node (RTX 2080 Ti)
WORKDIR="${1:-$PWD}"
PY="${PY:-/homes/lliel/jev/bin/python}"
[ -x "$PY" ] || PY="$(which python3.9 || which python)"

export HF_HOME="${HF_HOME:-/homes/lliel/hf}"
export TMPDIR="${TMPDIR:-/homes/lliel/tmp}"
export HF_HUB_DISABLE_XET=1
mkdir -p "$TMPDIR"

cd "$WORKDIR"

echo "=== [1/4] Python dependencies (using $PY) ==="
"$PY" -c "import pyarrow" 2>/dev/null || "$PY" -m pip install --quiet pyarrow
"$PY" -c "import tqdm" 2>/dev/null || "$PY" -m pip install --quiet tqdm
"$PY" -m pip install --no-deps -e .

echo "=== [2/4] Verify or build libriichi ==="
if ! "$PY" -c "import libriichi; print('libriichi ok:', libriichi.__version__)" 2>/dev/null; then
  if [ ! -d "third_party/Mortal" ]; then
    mkdir -p third_party
    git clone --depth 1 https://github.com/Equim-chan/Mortal.git third_party/Mortal
  fi
  cat > third_party/Mortal/libriichi/pyproject.toml <<'EOF'
[build-system]
requires = ["maturin>=1.0,<2.0"]
build-backend = "maturin"

[project]
name = "libriichi"
version = "0.1.0"
requires-python = ">=3.8"

[tool.maturin]
module-name = "libriichi"
EOF
  mkdir -p wheels
  (
    cd third_party/Mortal/libriichi
    "$PY" -m maturin build --release -i "$PY" --out "$WORKDIR/wheels"
  )
  WHL=$(ls -t wheels/libriichi-*.whl | head -1)
  "$PY" -m pip install --force-reinstall --no-deps "$WHL"
fi

echo "=== [3/4] Link or download third-party mortal3-b40c192 ONNX weights ==="
mkdir -p assets/mortal3
"$PY" - <<'PY'
import pathlib, shutil
from huggingface_hub import hf_hub_download
out = pathlib.Path("assets/mortal3")
for f in ("mortal.onnx", "model_meta.json", "grp.onnx", "tenpai.onnx"):
    dst = out / f
    if not dst.exists():
        shutil.copy2(hf_hub_download("hhim8826/mortal3-b40c192", f), dst)
print("mortal3 weights ready.")
PY

echo "=== [4/4] Download full hhim8826/tenhou-houou-mjai dataset (~6.75 GB) ==="
mkdir -p data/raw_full
"$PY" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="hhim8826/tenhou-houou-mjai",
    repo_type="dataset",
    local_dir="data/raw_full",
    allow_patterns=["*.parquet"],
)
print("Dataset download complete.")
PY
