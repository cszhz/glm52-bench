#!/usr/bin/env bash
# Wait for the k=4 decode to come up, then run AgentX c54 3600 s and summarize.
set -u
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1
W=/zzlfs/mtk/w4a8; sleep 120
D=$(ls -t $W/logs/decode-*.log | head -1); echo "decode log $D"
until grep -q "Application startup complete" $D; do
  grep -qE "EngineCore failed|Engine core initialization failed|Segmentation fault|Killed|UserFatal" $D && { echo "D FAIL $(date -u +%T)"; grep -nE "Error|Segmentation|Killed" $D | grep -vE "tpu_info|404|That’s|ActorHandle|572\]|error handler|8563" | head -8 | cut -c1-300; exit 1; }
  st=$(kubectl get pod -n w4a8 glm-pd-decode -o jsonpath='{.status.containerStatuses[0].state.terminated.reason}' 2>/dev/null); [[ -n "$st" ]] && { echo "D TERMINATED $st"; exit 4; }
  sleep 30
done
echo "D ready $(date -u +%T)"; grep -E "== restore|== restored|seeding" $D; grep -o 'num_speculative_tokens[^}]*' $D | head -1
sleep 60
bash $W/client/run_agentx.sh 54 3600 > /tmp/w4a8_bench_k4.out 2>&1
R=$(ls -td $W/results/agentx-* | head -1); echo "result $R"; tail -6 /tmp/w4a8_bench_k4.out
/opt/w4a8-venv-doc/bin/python - $R/aiperf_artifacts/profile_export_aiperf.json <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
dur=d["benchmark_duration"]["avg"]; isl=d["total_isl"]["avg"]; osl=d["total_osl"]["avg"]; n=d["request_count"]["avg"]
itl=d["inter_token_latency"]; ttft=d["time_to_first_token"]
print("dur %.0f s requests %d errors %s"%(dur,n,d.get("error_request_count",{}).get("avg")))
print("total tok/s/chip %.1f  Mtok/$ %.2f  out tok/s %.1f"%((isl+osl)/dur/8,(isl+osl)/dur/8*3600/1.21/1e6,osl/dur))
print("TPOT p50 %.2f p90 %.2f p99 %.2f ms ; TTFT p50 %.2f p90 %.2f s"%(itl["p50"],itl["p90"],itl["p99"],ttft["p50"]/1000,ttft["p90"]/1000))
PY
grep -h "== saved compile cache" $D
