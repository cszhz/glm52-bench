#!/usr/bin/env bash
# GLM-5.2 AgentX on GKE with the official InferenceX client (scripts/vllm/benchmark/inferencex/agentx_client.sh),
# same arguments as /zzlfs/mtk/vm-script/run_agentx.sh so GKE and VM numbers are comparable with the published
# InferenceX rows (tpuv7 GLM-5.2: --duration 3600, --fast 0 = 10 warmup requests per lane, model prefix glm5.2 =
# uncapped 1M-context trace corpus, GSM8K accuracy probe). Run on the dev box; the client runs detached inside the
# dsv41-bench pod (it mounts /zzlfs and has /usr/bin/python3.12, which /zzlfs/mtk/bench-venv links to).
#   bash run_agentx_k8s.sh <tag> <conc list, e.g. 1,16> [gsm8k limit, default 100; 0 = skip] [duration s, default 3600]
#   SVC=glm52-ax2-api (default; glm52-dp16.yaml's service is glm52-api); URL=... overrides SVC (exec deployments have no Service)   FAST=1: aiperf fast mode, quick A/B only
# Results: /zzlfs/mtk/results/agentx-gke-<tag>-<time>/ (client.log inside).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/../common.sh"
TAG=${1:?tag}; CONCS=${2:?conc list}; GSM=${3:-100}; DUR=${4:-3600}; FAST=${FAST:-0}
SVC=${SVC:-glm52-ax2-api}; BENCH_POD=${BENCH_POD:-dsv41-bench}
OUT=$MTK/results/agentx-gke-$TAG-$(date +%m%d-%H%M); mkdir -p "$OUT"
URL=${URL:-http://$SVC.$NS.svc.cluster.local:8000}   # exec 方式（deploy_glm.sh）没有 Service：URL=http://<h0 pod IP>:8000
kubectl -n "$NS" exec "$BENCH_POD" -- curl -sf -m 10 "$URL/v1/models" >/dev/null || { echo "server $URL not ready"; exit 1; }
kubectl -n "$NS" exec "$BENCH_POD" -- bash -c "export PATH=$MTK/bench-bin:$MTK/bench-venv/bin:\$PATH; cd $MTK/vllm-torchtpu; \
  setsid nohup bash scripts/vllm/benchmark/inferencex/agentx_client.sh --server-url $URL --conc-list '$CONCS' \
  --chips 8 --model-prefix '${MODEL_PREFIX:-glm5.2}' --precision fp8 --label 'glm52-gke-$TAG' --spec-method mtp \
  --tokenizer-dir $MTK/GLM-5.2-FP8-meta --results-dir '$OUT' --duration '$DUR' --fast '$FAST' --gsm8k-limit '$GSM' --gsm8k-conc 8 \
  > '$OUT/client.log' 2>&1 < /dev/null &"
echo "started in $BENCH_POD: $URL conc=$CONCS duration=$DUR -> $OUT/client.log"
