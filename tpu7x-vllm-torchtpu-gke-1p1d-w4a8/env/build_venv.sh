#!/usr/bin/env bash
# Build the w4a8 venv at /opt/w4a8-venv (same path the pods extract it to), then tar it to NFS.
# torch-tpu 0.3.0 (PyPI) + libtpu 0.0.53.2 + vLLM v0.29.0 (empty target) + vllm-torchtpu eed1342b (editable)
# + the rest pinned by env/constraints.txt (workdoc's image pip freeze). tpu_sync (paired with torch_tpu 0.3.0)
# is copied from /zzlfs/mtk/.venv (built 12-01, used by the earlier 1P1D Raiden runs).
set -euxo pipefail
W=/zzlfs/mtk/w4a8; V=/opt/w4a8-venv; UV=$W/tools/uv
export UV_CACHE_DIR=/tmp/w4a8-uv-cache UV_LINK_MODE=copy
sudo rm -rf $V; sudo mkdir -p $V; sudo chown $USER $V
$UV venv -p /usr/bin/python3.12 $V
export VIRTUAL_ENV=$V
$UV pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.13.0+cpu torchvision==0.28.0+cpu
VLLM_TARGET_DEVICE=empty $UV pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -c $W/env/constraints.txt \
  "vllm @ git+https://github.com/vllm-project/vllm.git@v0.29.0" torch==2.13.0+cpu torchvision==0.28.0+cpu
$UV pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -c $W/env/constraints.txt \
  -r $W/env/constraints.txt torch==2.13.0+cpu torchvision==0.28.0+cpu
$UV pip install --no-deps -e $W/vllm-torchtpu
S=/zzlfs/mtk/.venv/lib/python3.12/site-packages; T=$V/lib/python3.12/site-packages
cp -r --no-preserve=all $S/tpu_sync $T/; cp -r --no-preserve=all $S/tpu_sync_torch-*.dist-info $T/
find $T/tpu_sync -name '*.so' -exec chmod +x {} +
$V/bin/python -c "import torch, torch_tpu, vllm, vllm_torchtpu, tpu_sync; print(torch.__version__, torch_tpu.__version__ if hasattr(torch_tpu,'__version__') else '', vllm.__version__)"
$UV pip freeze > $W/env/pip-freeze.txt
tar -C $V -cf $W/w4a8-venv.tar .
ls -la $W/w4a8-venv.tar
# w4a8 patch: serialize + dedupe the gs:// config pulls of the API-server processes (race on config.json)
patch -d $V/lib/python3.12/site-packages -p1 < $W/env/patches/vllm-runai-pull-lock.patch
tar -C $V -cf $W/w4a8-venv.tar .
