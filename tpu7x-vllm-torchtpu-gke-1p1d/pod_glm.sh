#!/usr/bin/env bash
# 1P1D 版（12-07 从 ../gke-script/pod_glm.sh 拷贝）：在一台主机上起 vllm serve（k8s/glm52-d.yaml 的容器调用）：
#   INDEX=0|1 HEAD_IP=<h0 pod IP> bash pod_glm.sh <env 文件>
# 多机方式同 CI 的 .buildkite/kubernetes/mp_multihost_entry.sh：vLLM 原生多节点 DP，TPU_MULTIHOST_BACKEND=mp，
# h0 带 API（--api-server-count 1），h1 --headless --data-parallel-start-rank 8；两边同一个 --data-parallel-address，
# src/vllm_torchtpu/distributed/tpu_mp_multihost.py 用 TCPStore 交换 IP，组出 TORCH_TPU_SLICEBUILDER_ADDRESSES。
set -euo pipefail
source "${1:?env file}"
: "${INDEX:?}" "${HEAD_IP:?}"
umask 0000
ulimit -c 0
source "$VENV/bin/activate"
cd "$CODE_DIR"
export PYTHONPATH="$CODE_DIR/src${PY_OVERLAY:+:$PY_OVERLAY}${PYTHONPATH:+:$PYTHONPATH}"   # 盖过 venv 里 editable 安装的旧 checkout / 旧 runai
export POD_IP=${POD_IP:-$(ip -4 -o addr show eth0 | awk '{print $4}' | cut -d/ -f1)}
export VLLM_HOST_IP=$POD_IP
# Raiden P/D（store 模式）：这个地址只用来拼每个 engine 的 reshard store / dispatch 地址（按 dp_rank 索引，见
# tpu_connector._reshard_advertise_host）。store 由 engine 的 transfer-rank-0 worker 托管。
#   LAYOUT=nnodes：一个 engine 跨两台，store 在 head 上，两台都填 HEAD_IP
#     （12-07 第一次填本机 IP，h1 的 worker 去连自己的 :28100，30 s 超时）；
#   LAYOUT=dp：每台主机各自的 engine，填本机 IP（多个 DP engine 时要按 rank 给逗号列表）。
if [[ "${LAYOUT:-dp}" == nnodes ]]; then
  export TPU_RAIDEN_ADVERTISE_HOST=${TPU_RAIDEN_ADVERTISE_HOST:-$HEAD_IP}
else
  export TPU_RAIDEN_ADVERTISE_HOST=${TPU_RAIDEN_ADVERTISE_HOST:-$POD_IP}
fi
# --- 同 multihost_lib.sh pod_setup / use_mp_backend ---
export TPU_SKIP_MDS_QUERY=1
export MEGASCALE_COORDINATOR_ADDRESS='' MEGASCALE_NUM_SLICES='' MEGASCALE_PORT='' MEGASCALE_SLICE_ID=''
export TPU_PROCESS_ADDRESSES='' TPU_PROCESS_PORT='' TPU_WORKER_HOSTNAMES=''
export TPU_MULTIHOST_BACKEND=mp
# 占位 Job 给两个 pod 都写死了 TPU_WORKER_ID=0；GKE 给 JobSet 注入的是各自的 index
export TPU_WORKER_ID=$INDEX
# --- 缓存放本地盘（节点启动盘），和 DSv4.1 的 /tmp/vllm-cache 分开 ---
# 12-08: GLM_VLLM_CACHE_ROOT (env file) keeps the torch.compile cache on /zzlfs across pod recreation
export TMPDIR=/tmp/glm-tmp VLLM_CACHE_ROOT=${GLM_VLLM_CACHE_ROOT:-/tmp/glm-vllm-cache} VLLM_XLA_CACHE_PATH=/tmp/glm-xla-cache
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$VLLM_XLA_CACHE_PATH"
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-7200} PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
# LAYOUT=dp（默认）：DP 跨主机（vLLM 原生多节点 DP，h1 --headless --data-parallel-start-rank）。
# LAYOUT=nnodes：一个实例的 TP（/DCP）跨主机（--nnodes/--node-rank/--master-addr，h1 --headless；
#   tpu_mp_multihost.prepare_mp_multihost_env 组切片）。
# shellcheck disable=SC2206
COMMON=("$MODEL_URI" --load-format runai_streamer --served-model-name "$SERVED_MODEL_NAME" --tokenizer "$TOKENIZER_DIR"
  --tensor-parallel-size "$TP_SIZE" $SERVE_ARGS_EXTRA ${EXTRA_ARGS:-})
if [[ "${LAYOUT:-dp}" == nnodes ]]; then
  ARGS=("${COMMON[@]}" --nnodes "$NNODES" --node-rank "$INDEX" --master-addr "$HEAD_IP" --master-port "$MASTER_PORT")
  WORKER_ARGS=(--headless)
else
  ARGS=("${COMMON[@]}" --data-parallel-size "$DP_SIZE" --data-parallel-size-local "$DP_LOCAL"
    --data-parallel-address "$HEAD_IP" --data-parallel-rpc-port "$DP_RPC_PORT")
  WORKER_ARGS=(--headless --data-parallel-start-rank $((INDEX * DP_LOCAL)))
fi
echo "glm host=$INDEX layout=${LAYOUT:-dp} pod=$(hostname) ip=$POD_IP head=$HEAD_IP code=$CODE_DIR commit=$(git rev-parse --short HEAD) venv=$VENV"
echo "args: ${ARGS[*]}"
env | grep -E '^(TPU_|USE_MOE|FUSED_MOE|LIBTPU|VLLM_TPU|VLLM_DCP)' | sort | sed 's/^/env: /'
if [[ "$INDEX" == 0 ]]; then
  [[ "${LAYOUT:-dp}" == dp ]] && ARGS+=(--api-server-count 1)
  exec vllm serve "${ARGS[@]}" --host 0.0.0.0 --port "$PORT"
else
  exec vllm serve "${ARGS[@]}" "${WORKER_ARGS[@]}"
fi
