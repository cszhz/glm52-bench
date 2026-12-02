#!/usr/bin/env bash
# GLM-5.2 两机部署（抢占方式）：用 PriorityClass zzl-tpu-workload 的 Job 抢占 2x2x2 节点上的 DWS 占位 pod。
#   bash deploy_glm_k8s.sh [yaml，默认 glm52-dp16.yaml]
# 1. 把占位 Job 的 backoffLimit 调到 1000：被抢占的 pod 计入失败次数，zzl-tpuv7-8-job 原来是 6 且已失败 6 次，
#    再失败一次整个 Job 就 Failed、另一个占位 pod 也被终止，之后没有 pod 占着节点，DWS 容量可能被回收。
# 2. apply PriorityClass + GLM yaml；调度器抢占占位 pod，GLM pod 落到同一批节点；占位 Job 重建的 pod Pending。
# 3. 等 GLM 两个 pod Running、host 0 Ready（16 个 DP rank 全部就绪），冒烟。
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/../common.sh"
YAML=${1:-$HERE/glm52-dp16.yaml}
# Job 名取自 yaml 里 kind: Job 的 metadata.name（glm52-dp16 / glm52-agentx）
JOB=$(python3 -c "import sys,re; d=open(sys.argv[1]).read(); m=re.search(r'kind: Job\nmetadata:\n  name: (\S+)', d); print(m.group(1))" "$YAML")
mkdir -p "$LOG_DIR"

for j in zzl-tpuv7-8-job zzl-tpuv7-4q-job; do
  b=$(kubectl -n "$NS" get job "$j" -o jsonpath='{.spec.backoffLimit}')
  if [[ "${b:-0}" -lt 1000 ]]; then
    kubectl -n "$NS" patch job "$j" --type=merge -p '{"spec":{"backoffLimit":1000}}' >/dev/null && echo "$j backoffLimit $b -> 1000"
  fi
done

# WAIT_ONLY=1：Job 已经 apply 过，只等就绪 + 冒烟
if [[ "${WAIT_ONLY:-0}" != 1 ]]; then
  # 上一次的 Job（失败或完成）不能原地重跑，先删掉；foreground 级联：等它的 pod 真正消失，
  # 否则 Terminating 的旧 pod 会被下面当成新 pod（旧 pod 还 Ready 时会误报就绪）
  kubectl -n "$NS" delete job "$JOB" --ignore-not-found --cascade=foreground --wait=true
  kubectl apply -f "$HERE/priorityclass.yaml" -f "$YAML" || exit 1
fi
# 当前 Job 的 pod，排除正在删除的
live_pods() {
  kubectl -n "$NS" get pods -l "job-name=$JOB${1:+,batch.kubernetes.io/job-completion-index=$1}" -o json | python3 -c '
import json,sys
for p in json.load(sys.stdin)["items"]:
    if not p["metadata"].get("deletionTimestamp"):
        print(p["metadata"]["name"], p["status"].get("phase"), p["spec"].get("nodeName") or "<none>")'
}

echo "== waiting for $JOB pods to be scheduled (preempting the placeholders)"
for i in $(seq 120); do
  out=$(live_pods)
  [[ $(grep -c Running <<<"$out") == 2 ]] && break
  (( i % 6 == 1 )) && echo "$out"
  sleep 5
done
echo "$out"
kubectl -n "$NS" get pods -l job-name=zzl-tpuv7-8-job -o custom-columns=PLACEHOLDER:.metadata.name,S:.status.phase,NODE:.spec.nodeName --no-headers

echo "== waiting for host 0 to be Ready (model load + compile; up to 3h)"
H0=$(live_pods 0 | awk '{print $1}' | head -1)
echo "host 0 pod: $H0"
for i in $(seq 1080); do
  ready=$(kubectl -n "$NS" get pod "$H0" -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null)
  [[ "$ready" == true ]] && { echo "READY $(date +%T)"; break; }
  failed=$(kubectl -n "$NS" get pods -l job-name=$JOB -o jsonpath='{range .items[*]}{.status.phase}{"\n"}{end}' | grep -cE "Failed|Succeeded")
  [[ "$failed" != 0 ]] && { echo "ERROR: a $JOB pod exited"; kubectl -n "$NS" get pods -l job-name=$JOB; for p in $(kubectl -n "$NS" get pods -l job-name=$JOB -o name); do kubectl -n "$NS" logs "$p" --tail=20 | cut -c1-250; done; exit 1; }
  (( i % 6 == 1 )) && echo "$(date +%T) waiting: $(kubectl -n "$NS" logs "$H0" --tail=1 2>/dev/null | cut -c1-150)"
  sleep 10
done
[[ "$ready" == true ]] || { echo TIMEOUT; exit 2; }

# API Service：glm52-dp16 的叫 glm52-api，其余 <job>-api
API_SVC=${JOB}-api; [[ $JOB == glm52-dp16 ]] && API_SVC=glm52-api
echo "== smoke via service $API_SVC (from dsv41-bench)"
kubectl -n "$NS" exec dsv41-bench -- bash -c "curl -s $API_SVC:8000/v1/models | head -c 300; echo; curl -s -m 600 $API_SVC:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{\"model\":\"zai-org/GLM-5.2-FP8\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer briefly.\"}],\"max_tokens\":64,\"temperature\":0}'; echo"
echo "API: http://$API_SVC.$NS.svc.cluster.local:8000  (pod IP $(pod_ip "$H0"):8000)"
