#!/usr/bin/env bash
# Deploy the 1P1D D (k8s/glm52-d.yaml) by preemption on node pool zzl-np-tpuv7-8.
#   bash deploy_d.sh            # apply + wait for host 0 Ready + smoke
#   WAIT_ONLY=1 bash deploy_d.sh  # already applied: only wait + smoke
# 1. Delete the previous glm52-d Job (a finished/failed Job cannot rerun), waiting for its pods to go away.
# 2. apply. The PriorityClass zzl-tpu-workload-high (1100) preempts the pods on these nodes (ds2p2d-d16, 1000).
# 3. Wait for both pods Running on $D_POOL, then for host 0 Ready (load + compile, up to 3 h), then smoke.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/common.sh"
YAML=${YAML:-$HERE/k8s/glm52-d.yaml}
mkdir -p "$LOG_DIR"
kubectl get priorityclass zzl-tpu-workload-high >/dev/null || { echo "PriorityClass zzl-tpu-workload-high missing"; exit 1; }

if [[ "${WAIT_ONLY:-0}" != 1 ]]; then
  echo "== before: pods on $D_POOL"
  kubectl get pods -A -o wide --no-headers | grep -E "$(kubectl get nodes -l cloud.google.com/gke-nodepool=$D_POOL -o jsonpath='{.items[*].metadata.name}' | tr ' ' '|')" | grep -vE "kube-system|gmp-system"
  kubectl -n "$NS" delete job "$D_JOB" --ignore-not-found --cascade=foreground --wait=true
  kubectl apply -f "$YAML" || exit 1
fi

live_pods() {
  kubectl -n "$NS" get pods -l "job-name=$D_JOB" -o json | python3 -c '
import json,sys
for p in json.load(sys.stdin)["items"]:
    if not p["metadata"].get("deletionTimestamp"):
        print(p["metadata"]["name"], p["status"].get("phase"), p["spec"].get("nodeName") or "<none>")'
}
echo "== waiting for $D_JOB pods to be scheduled (preempting)"
for i in $(seq 120); do
  out=$(live_pods)
  [[ $(grep -c Running <<<"$out") == 2 ]] && break
  (( i % 6 == 1 )) && echo "$out"
  sleep 5
done
echo "$out"
[[ $(grep -c Running <<<"$out") == 2 ]] || { echo "pods not Running after 10 min"; kubectl -n "$NS" describe pods -l job-name=$D_JOB | grep -A8 Events; exit 1; }
echo "== displaced pods now:"
kubectl -n "$NS" get pods -l 'app in (ds2p2d-d16)' -o custom-columns=POD:.metadata.name,S:.status.phase,NODE:.spec.nodeName --no-headers
kubectl -n "$NS" get pods -l job-name=zzl-tpuv7-8b-job -o custom-columns=POD:.metadata.name,S:.status.phase,NODE:.spec.nodeName --no-headers

H0=$(d_pod 0)
echo "== waiting for host 0 ($H0) Ready (model load + compile; up to 3h). log: $LOG_DIR/glm-d-h0-*.log"
ready=false
for i in $(seq 1080); do
  ready=$(kubectl -n "$NS" get pod "$H0" -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null)
  [[ "$ready" == true ]] && { echo "READY $(date +%T)"; break; }
  failed=$(kubectl -n "$NS" get pods -l job-name=$D_JOB -o jsonpath='{range .items[*]}{.status.phase}{"\n"}{end}' | grep -cE "Failed|Succeeded")
  if [[ "$failed" != 0 ]]; then
    echo "ERROR: a $D_JOB pod exited"; kubectl -n "$NS" get pods -l job-name=$D_JOB
    for p in $(kubectl -n "$NS" get pods -l job-name=$D_JOB -o name); do echo "--- $p"; kubectl -n "$NS" logs "$p" --tail=30 | cut -c1-250; done
    exit 1
  fi
  (( i % 6 == 1 )) && echo "$(date +%T) waiting: $(kubectl -n "$NS" logs "$H0" --tail=1 2>/dev/null | cut -c1-150)"
  sleep 10
done
[[ "$ready" == true ]] || { echo TIMEOUT; exit 2; }

echo "== smoke (D alone: no kv_transfer_params, so it prefills locally)"
kx "$H0" "curl -s localhost:$D_PORT/v1/models | head -c 300; echo; curl -s -m 600 localhost:$D_PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{\"model\":\"zai-org/GLM-5.2-FP8\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer briefly.\"}],\"max_tokens\":64,\"temperature\":0}'; echo"
echo "D API: http://glm52-d-api.$NS.svc.cluster.local:$D_PORT  (pod IP $(pod_ip "$H0"):$D_PORT)"
