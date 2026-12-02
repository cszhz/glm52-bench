#!/usr/bin/env bash
# 删掉 GLM Job / Service；占位 Job 的 Pending pod 随后调度回 2x2x2 节点，重新占住 DWS 容量。
#   bash undeploy_glm_k8s.sh [yaml]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/../common.sh"
kubectl delete -f "${1:-$HERE/glm52-dp16.yaml}" --wait=true
echo "== waiting for the placeholders to take the nodes back"
for i in $(seq 60); do
  out=$(kubectl -n "$NS" get pods -l job-name=zzl-tpuv7-8-job -o custom-columns=N:.metadata.name,S:.status.phase,NODE:.spec.nodeName --no-headers)
  [[ $(grep -c Running <<<"$out") == 2 ]] && break; sleep 5
done
echo "$out"
