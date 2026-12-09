#!/usr/bin/env bash
# Delete the D Job and its Services. The pods it preempted (ds2p2d-d16, if still Pending) can then return to the nodes.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/common.sh"
kubectl delete -f "${YAML:-$HERE/k8s/glm52-d.yaml}" --wait=true
sleep 20
kubectl -n "$NS" get pods -o wide --no-headers | grep -E "ds2p2d-d16|zzl-tpuv7-8b-job|$D_JOB"
