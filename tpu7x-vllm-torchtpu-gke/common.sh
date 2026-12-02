# shellcheck shell=bash
# GLM-5.2 on the 2x2x2 v7x slice of GKE cluster zzl-tpu-gke（复用 DWS 占位 pod，不删不改 Job）。在开发机上 source。
#   h0 = zzl-tpuv7-8-job completion-index 0（head，对外 API :8000）
#   h1 = zzl-tpuv7-8-job completion-index 1（headless，DP rank 8-15）
# pod 的初始化（/dev/shm 扩容、挂 NFS、装 python3.12）沿用 DSv4.1 那套：
#   /zzlfs/temu/vllm-torchtpu-1p1d/gke-script/prep_pod.sh p0 p1
NS=${NS:-default}
P_JOB=${P_JOB:-zzl-tpuv7-8-job}
MAIN_C=${MAIN_C:-zzl-container}
MTK=${MTK:-/zzlfs/mtk}
GKE_DIR=${GKE_DIR:-$MTK/gke-script}
LOG_DIR=${LOG_DIR:-$MTK/logs}
PREP=${PREP:-/zzlfs/temu/vllm-torchtpu-1p1d/gke-script/prep_pod.sh}

host_pod() {   # host_pod 0|1
  kubectl -n "$NS" get pod -l "job-name=$P_JOB,batch.kubernetes.io/job-completion-index=$1" \
    --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}' 2>/dev/null
}
pod_ip() { kubectl -n "$NS" get pod "$1" -o jsonpath='{.status.podIP}'; }
kx() { local pod=$1; shift; kubectl -n "$NS" exec "$pod" -c "$MAIN_C" -- bash -c "$*"; }
