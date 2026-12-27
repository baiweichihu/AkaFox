# syntax=docker/dockerfile:1
# AkaFox 24/7 RiichiLab Hosting Container for Hugging Face Spaces (Docker SDK)
#
# Multi-stage build:
#   Stage 1 (builder): Compiles the `libriichi` Python wheel from pinned upstream
#                      Equim-chan/Mortal (Rust edition 2024 + maturin).
#                      Note: `third_party/` is gitignored in the main repo, so
#                      fetching the pinned commit directly keeps HF Spaces builds
#                      100% self-contained without pushing Rust vendored trees.
#   Stage 2 (runtime): Lean torch-free Python 3.12 runtime (~300 MB) containing
#                      only `onnxruntime`, `numpy`, `websockets`, `libriichi`,
#                      `akafox`, the 8.90 MB MapleNet INT8 ONNX model, and the
#                      ~21 KB R3a pure rule-tree asset.
#
# Local build from repository root:
#   docker build -f deploy/hf_spaces/Dockerfile -t akafox-riichilab .
#   docker run --rm -p 7860:7860 -e RIICHILAB_BOT_TOKEN=... akafox-riichilab

# ---------------------------------------------------------------------------
# Stage 1: Build `libriichi` wheel
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ARG LIBRIICHI_REPO=https://github.com/Equim-chan/Mortal.git
ARG LIBRIICHI_COMMIT=0cff2b52982be5b1163aa9a62fb01f03ce91e0d2

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/root/.cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# libriichi/Cargo.toml uses Rust edition = "2024" (requires rustc >= 1.85)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain stable \
    && rustc --version \
    && cargo --version

RUN pip install --no-cache-dir "maturin>=1.7,<2.0"

WORKDIR /build
RUN git init Mortal \
    && cd Mortal \
    && git remote add origin "${LIBRIICHI_REPO}" \
    && git fetch --depth 1 origin "${LIBRIICHI_COMMIT}" \
    && git checkout FETCH_HEAD

# Ensure maturin build metadata exists for `libriichi`
RUN cat <<'EOF' > /build/Mortal/libriichi/pyproject.toml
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

WORKDIR /build/Mortal/libriichi
RUN mkdir -p /wheels \
    && CARGO_PROFILE_RELEASE_LTO=thin \
       maturin build --release --interpreter python3 --out /wheels

# ---------------------------------------------------------------------------
# Stage 2: Minimal Runtime (Torch-Free, Non-Root, HF Spaces Port 7860)
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOST=0.0.0.0 \
    PORT=7860 \
    LOG_ROOT=/tmp/akafox_riichilab \
    MAPLENET_MODEL_PATH=/app/assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx \
    MAPLENET_MODE=ranked \
    MAPLENET_THREADS=2 \
    RULE_BOT_MODEL_PATH=/app/assets/akafox_rule_tree_r3a/rule_tree_optimal.json \
    RULE_BOT_MODE=ranked

WORKDIR /app

# Install minimal runtime dependencies + compiled libriichi wheel (NO PyTorch)
COPY --from=builder /wheels /tmp/wheels
RUN pip install --no-cache-dir \
        "numpy>=1.26,<3" \
        "onnxruntime>=1.18,<2" \
        "websockets>=12,<16" \
        /tmp/wheels/libriichi-*.whl \
    && rm -rf /tmp/wheels

# Copy AkaFox package, runner script, HF Spaces supervisor, and lightweight assets
COPY pyproject.toml /app/pyproject.toml
COPY src/akafox /app/src/akafox
COPY scripts/riichilab_bot.py /app/scripts/riichilab_bot.py
COPY deploy/hf_spaces/app.py /app/deploy/hf_spaces/app.py
COPY assets/akafox_maplenet_6L_256_int8 /app/assets/akafox_maplenet_6L_256_int8
COPY assets/akafox_rule_tree_r3a /app/assets/akafox_rule_tree_r3a

RUN pip install --no-cache-dir --no-deps /app

# HF Spaces runs containers as UID 1000; keep logs under /tmp with explicit ownership
RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/akafox_riichilab/maplenet /tmp/akafox_riichilab/rule_bot \
    && chown -R 1000:1000 /app /tmp/akafox_riichilab

USER 1000
EXPOSE 7860

CMD ["python", "deploy/hf_spaces/app.py"]
