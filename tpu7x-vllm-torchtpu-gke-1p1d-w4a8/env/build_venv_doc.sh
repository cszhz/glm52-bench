#!/usr/bin/env bash
# Strict-workdoc venv at /opt/w4a8-venv-doc (pods extract it to the same path), tarred to NFS.
# Package versions = the workdoc server image table: torch 2.13.0+cpu, torch-tpu 0.1.1+release.2026.9.22.20261003154636
# (built from public source per the workdoc, Step 1), libtpu 0.0.47, tpu-sync-torch 0.0.1.dev20261012084241,
# jax 0.11.2, vLLM v0.29.0, ray 2.58.0, transformers 5.14.1; the rest pinned by env/constraints-doc.txt.
# vllm-torchtpu = eed1342b (worktree vllm-torchtpu-doc, no patches). Additions not in the workdoc image, needed for
# gs:// weights only: runai-model-streamer[gcs] + the API-server pull-lock patch.
# Usage: bash build_venv_doc.sh <torch_tpu wheel>
set -euxo pipefail
WHL=${1:?torch_tpu wheel}
W=/zzlfs/mtk/w4a8; V=/opt/w4a8-venv-doc; UV=$W/tools/uv
export UV_CACHE_DIR=/tmp/w4a8-uv-cache UV_LINK_MODE=copy
sudo rm -rf $V; sudo mkdir -p $V; sudo chown $USER $V
$UV venv -p /usr/bin/python3.12 $V
export VIRTUAL_ENV=$V
EXTRA=(--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu
       --find-links "$(dirname "$WHL")" -c $W/env/constraints-doc.txt)
$UV pip install "${EXTRA[@]}" torch==2.13.0+cpu torchvision==0.28.0+cpu "$WHL"
VLLM_TARGET_DEVICE=empty $UV pip install "${EXTRA[@]}" \
  "vllm @ git+https://github.com/vllm-project/vllm.git@v0.29.0" torch==2.13.0+cpu torchvision==0.28.0+cpu
$UV pip install "${EXTRA[@]}" -r $W/env/constraints-doc.txt torch==2.13.0+cpu torchvision==0.28.0+cpu "runai-model-streamer[gcs]>=0.15.7"
$UV pip install --no-deps -e $W/vllm-torchtpu-doc
patch -d $V/lib/python3.12/site-packages -p1 < $W/env/patches/vllm-runai-pull-lock.patch
$V/bin/python -c "import torch, torch_tpu, vllm, vllm_torchtpu, tpu_sync; print(torch.__version__, vllm.__version__)"
$UV pip freeze > $W/env/pip-freeze-doc.txt
grep -E "^(torch|torch-tpu|libtpu|jax|tpu-sync-torch|ray|transformers|runai)" $W/env/pip-freeze-doc.txt
tar -C $V -cf $W/w4a8-venv-doc.tar .
ls -la $W/w4a8-venv-doc.tar
