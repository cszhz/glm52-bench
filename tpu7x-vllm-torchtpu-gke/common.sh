# shellcheck shell=bash
# GLM-5.2 on the 2x2x2 v7x slice of GKE cluster zzl-tpu-gke（复用 DWS 占位 pod，不删不改 Job）。在开发机上 source。
#   h0 = $P_JOB completion-index 0（head，对外 API :8000）
#   h1 = $P_JOB completion-index 1（headless）
# 12-03 起占位 Job 是 zzl-tpuv7-8b-job（节点池 zzl-np-tpuv7-8b、ProvisioningRequest zzl-tpuv7-8b-pr）；
# 旧的 zzl-tpuv7-8-job 的 pod 自 11-29 起一直 Pending。换回旧 Job：P_JOB=zzl-tpuv7-8-job。
# pod 的初始化（/dev/shm 扩容、挂 NFS、装 python3.12）沿用 DSv4.1 那套：
#   prep_pod.sh p0 p1（本目录，12-02 从 /zzlfs/temu/vllm-torchtpu-1p1d/gke-script 挪过来）
NS=${NS:-default}
# kubectl：开发机没有 gke-gcloud-auth-plugin，用 tools/make_kubeconfig.sh 生成的 exec 凭证 kubeconfig（每次调用现取 gcloud token，长时间等待不会过期）
export PATH=/snap/google-cloud-cli/current/bin:$PATH
export KUBECONFIG=${KUBECONFIG_GLM:-/tmp/kc-zzl-exec}
[[ -s "$KUBECONFIG" ]] || bash "$(dirname "${BASH_SOURCE[0]}")/tools/make_kubeconfig.sh" "$KUBECONFIG" >/dev/null
P_JOB=${P_JOB:-zzl-tpuv7-8b-job}
MAIN_C=${MAIN_C:-zzl-container}
MTK=${MTK:-/zzlfs/mtk}
GKE_DIR=${GKE_DIR:-$MTK/gke-script}
LOG_DIR=${LOG_DIR:-$MTK/logs}
PREP=${PREP:-$GKE_DIR/prep_pod.sh}

host_pod() {   # host_pod 0|1
  kubectl -n "$NS" get pod -l "job-name=$P_JOB,batch.kubernetes.io/job-completion-index=$1" \
    --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}' 2>/dev/null
}
pod_ip() { kubectl -n "$NS" get pod "$1" -o jsonpath='{.status.podIP}'; }
kx() { local pod=$1; shift; kubectl -n "$NS" exec "$pod" -c "$MAIN_C" -- bash -c "$*"; }
