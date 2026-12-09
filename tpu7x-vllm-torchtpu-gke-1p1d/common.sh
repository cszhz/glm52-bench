# shellcheck shell=bash
# GLM-5.2 1P1D on GKE zzl-tpu-gke. Source this on the dev box.
#   D = Job glm52-d (k8s/glm52-d.yaml): 2 hosts on node pool zzl-np-tpuv7-8 (2x2x2, 8 chips / 16 devices),
#       one vLLM instance across both hosts (TP16 x DCP16 + EP16, --nnodes 2). API on host 0 at :$D_PORT.
#   P = TODO (not deployed yet).
NS=${NS:-default}
# kubectl: the dev box has no gke-gcloud-auth-plugin. tools/make_kubeconfig.sh writes a kubeconfig whose exec
# credential fetches a fresh gcloud token on every call, so long waits do not hit the 1 h token expiry.
export PATH=/snap/google-cloud-cli/current/bin:$PATH
export KUBECONFIG=${KUBECONFIG_GLM:-/tmp/kc-zzl-exec}
[[ -s "$KUBECONFIG" ]] || bash "$(dirname "${BASH_SOURCE[0]}")/tools/make_kubeconfig.sh" "$KUBECONFIG" >/dev/null
MTK=${MTK:-/zzlfs/mtk}
GKE_DIR=${GKE_DIR:-$MTK/gke-script-1p1d}
LOG_DIR=${LOG_DIR:-$MTK/logs}
D_JOB=${D_JOB:-glm52-d}
D_PORT=${D_PORT:-8200}
D_POOL=${D_POOL:-zzl-np-tpuv7-8}

d_pod() {   # d_pod 0|1 -> live (not terminating) pod of the D Job at that completion index
  kubectl -n "$NS" get pods -l "job-name=$D_JOB,batch.kubernetes.io/job-completion-index=$1" -o json | python3 -c '
import json,sys
for p in json.load(sys.stdin)["items"]:
    if not p["metadata"].get("deletionTimestamp"):
        print(p["metadata"]["name"]); break'
}
pod_ip() { kubectl -n "$NS" get pod "$1" -o jsonpath='{.status.podIP}'; }
kx() { local pod=$1; shift; kubectl -n "$NS" exec "$pod" -c vllm -- bash -c "$*"; }
