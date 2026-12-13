#!/usr/bin/env bash
# AgentX client for the w4a8 FP4 1P1D repro, run on the dev box (pod IPs are routable from it; the
# default-pool has no room for the workdoc's 8-CPU / 64 GiB client pod).
# aiperf flags are the workdoc's proxy-client.yaml client flags verbatim; aiperf comes from
# agentx-harness==1.0.14 (InferenceX inferencex-e2e/infx/bench/agentic/requirements.txt) in /opt/w4a8-client.
# Usage: bash run_agentx.sh [concurrency=54] [duration=3600]
set -euo pipefail
CONC=${1:-54}; DUR=${2:-3600}
W=/zzlfs/mtk/w4a8
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1   # kubectl + kubeconfig only
ip() { kubectl get pod -n w4a8 "$1" -o jsonpath='{.status.podIP}'; }
PROXY=$(ip glm-pd-proxy); PREFILL=$(ip glm-pd-prefill); DECODE=$(ip glm-pd-decode)
OUT=$W/results/agentx-c${CONC}-${DUR}-$(date -u +%m%d-%H%M); mkdir -p "$OUT"
exec > >(tee -a "$OUT/client.log") 2>&1
echo "proxy=$PROXY prefill=$PREFILL decode=$DECODE conc=$CONC dur=$DUR out=$OUT"
export HF_HOME=$W/client/hf
export AIPERF_DATASET_CONFIGURATION_TIMEOUT=1800 AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT=1800
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0 AIPERF_DATASET_WEKA_PARALLEL_WORKERS=16
export AIPERF_DATASET_MMAP_CACHE_DIR=/tmp/w4a8_aiperf_mmap_cache AIPERF_EXPERIMENTAL_FAST=0
source /opt/w4a8-client/bin/activate
for u in $PREFILL:8000/health $DECODE:7200/health $PROXY:10000/healthcheck; do
  until curl -sf "http://$u" >/dev/null; do sleep 10; done
  echo "ready: $u"
done
aiperf profile --scenario inferencex-agentx-mvp \
  --url http://$PROXY:10000 \
  --endpoint /v1/chat/completions --endpoint-type chat --streaming \
  --model zai-org/GLM-5.2-FP8 --tokenizer zai-org/GLM-5.2-FP8 \
  --tokenizer-trust-remote-code \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --num-dataset-entries 393 --max-context-length 1048576 \
  --concurrency "$CONC" --benchmark-duration "$DUR" \
  --warmup-requests-per-lane 10 --warmup-grace-period 1800 \
  --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
  --trace-idle-gap-cap-seconds 300 \
  --random-seed 42 --failed-request-threshold 0.10 \
  --use-server-token-count --no-gpu-telemetry \
  --stats-interval 30 --slice-duration 1.0 \
  --server-metrics http://$PREFILL:8000/metrics \
  --output-artifact-dir "$OUT/aiperf_artifacts"
python3 - "$OUT" <<'EOF'
import json, sys
d = json.load(open(f"{sys.argv[1]}/aiperf_artifacts/profile_export_aiperf.json"))
chips, dur = 8, d["benchmark_duration"]["avg"]
tps = (d["total_isl"]["avg"] + d["total_osl"]["avg"]) / dur / chips
print(f"total tok/s/chip  {tps:,.1f}")
print(f"Mtok/$ at $1.21   {tps * 3600 / 1.21 / 1e6:.2f}")
print(f"p90 interactivity {1000 / d['inter_token_latency']['p90']:.1f} tok/s/user")
print(f"p90 TTFT          {d['time_to_first_token']['p90'] / 1000:.2f} s")
print(f"requests          {d['request_count']['avg']:.0f}")
EOF
