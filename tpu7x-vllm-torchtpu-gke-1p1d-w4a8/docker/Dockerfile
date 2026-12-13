# GLM-5.2/5.3 FP4 (W4A8) 1P1D server image = the stack of the 12-10 17:22 run
# (29,764 tok/s/chip, 88.55 Mtok/$, P90 interactivity 95.4; results/agentx-c54-3600-1210-1722).
# Mirrors env/build_venv_doc.sh: torch 2.13.0+cpu, torch-tpu 0.1.1+release.2026.9.22.20261003154636
# (built from public source per the workdoc, sha256 65acf3096f6b...), libtpu 0.0.47,
# tpu-sync-torch 0.0.1.dev20261012084241, jax 0.11.2, vLLM v0.29.0 (empty target), ray 2.58.0,
# transformers 5.14.1, vllm-torchtpu eed1342b (glm-agentx, no patches), runai-model-streamer[gcs]
# + the API-server pull-lock patch (only needed when the model is a gs:// URI).
#
# Build context = this directory:
#   extras/torch_tpu-0.1.1+release...whl   (from /zzlfs/mtk/w4a8/wheels)
#   extras/constraints.txt                 (env/constraints-doc.txt: the workdoc image's pip freeze)
#   extras/vllm-runai-pull-lock.patch      (env/patches)
# docker buildx build --platform linux/amd64 -t glm52-w4a8:eed1342b-tt011 .
#
# ubuntu 24.04 ships Python 3.12.3, the interpreter the tested venv used.
FROM --platform=linux/amd64 ubuntu:24.04

ARG VLLM_TORCHTPU_REPO=https://github.com/vllm-project/vllm-torchtpu
ARG VLLM_TORCHTPU_COMMIT=eed1342bb9ba11953a3d1c4205623d3893029cde
ARG VLLM_REF=v0.29.0
ARG UV_VERSION=0.13.13

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=300

# python3.12 + git (vLLM / vllm-torchtpu from git) + the runtime libs the serving pods installed at start:
# RDMA (tpu_sync's raw transfer needs libibverbs.so.1), numa, curl/procps for health checks.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv libpython3.12 python3-pip git curl ca-certificates procps patch \
        libibverbs1 librdmacm1 ibverbs-providers libnuma1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m pip install --no-cache-dir --break-system-packages uv==${UV_VERSION} \
    && uv venv -p /usr/bin/python3.12 ${VIRTUAL_ENV}

COPY extras/ /extras/

# Same order as build_venv_doc.sh: torch + torch-tpu wheel, vLLM (empty target), the pinned rest.
RUN uv pip install --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --find-links /extras -c /extras/constraints.txt \
        torch==2.13.0+cpu torchvision==0.28.0+cpu \
        /extras/torch_tpu-0.1.1+release.2026.9.22.20261003154636-cp312-cp312-manylinux_2_31_x86_64.whl \
 && VLLM_TARGET_DEVICE=empty uv pip install --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --find-links /extras -c /extras/constraints.txt \
        "vllm @ git+https://github.com/vllm-project/vllm.git@${VLLM_REF}" \
        torch==2.13.0+cpu torchvision==0.28.0+cpu \
 && uv pip install --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --find-links /extras -c /extras/constraints.txt \
        -r /extras/constraints.txt torch==2.13.0+cpu torchvision==0.28.0+cpu \
        "runai-model-streamer[gcs]>=0.15.7" \
 && rm -rf /root/.cache/uv

# vllm-torchtpu at the workdoc commit, no deps (everything above is the pinned stack).
RUN git clone --filter=blob:none ${VLLM_TORCHTPU_REPO} /workspace/vllm-torchtpu \
 && git -C /workspace/vllm-torchtpu checkout ${VLLM_TORCHTPU_COMMIT} \
 && uv pip install --no-deps -e /workspace/vllm-torchtpu

# gs:// model URIs: serialize + dedupe the config pulls of the API-server processes
# (without it, 8 API servers race on config.json and decode dies at startup).
RUN patch -d ${VIRTUAL_ENV}/lib/python3.12/site-packages -p1 < /extras/vllm-runai-pull-lock.patch \
 && rm -rf /extras

RUN python -c "import torch, torch_tpu, vllm, vllm_torchtpu, tpu_sync, runai_model_streamer; \
import importlib.metadata as m; \
print({p: m.version(p) for p in ['torch','torch-tpu','libtpu','jax','vllm','tpu-sync-torch','ray','transformers']})"

WORKDIR /workspace
