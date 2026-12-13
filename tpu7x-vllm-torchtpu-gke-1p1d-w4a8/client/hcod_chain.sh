#!/usr/bin/env bash
# D on high_c_opt + decode levers (HCO_D=1), P unchanged: wait D ready, pd_gate, AgentX c54 3600 s, summarize.
set -u
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1
W=/zzlfs/mtk/w4a8; sleep 120
ip() { kubectl get pod -n w4a8 "$1" -o jsonpath='{.status.podIP}'; }
D=$(ls -t $W/logs/decode-*.log | head -1); echo "decode log $D"
until grep -q "Application startup complete" $D; do
  grep -qE "EngineCore failed|Engine core initialization failed|Segmentation fault|Killed|UserFatal" $D && { echo "D FAIL $(date -u +%T)"; grep -nE "Error|Segmentation|Killed" $D | grep -vE "tpu_info|404|That’s|ActorHandle|572\]|error handler|8563" | head -8 | cut -c1-300; exit 1; }
  st=$(kubectl get pod -n w4a8 glm-pd-decode -o jsonpath='{.status.containerStatuses[0].state.terminated.reason}' 2>/dev/null); [[ -n "$st" ]] && { echo "D TERMINATED $st"; exit 4; }
  sleep 30
done
echo "D ready $(date -u +%T)"; grep -E "== restored|vllm_torchtpu from" $D
sleep 60
PX=$(ip glm-pd-proxy); PF=$(ip glm-pd-prefill); DC=$(ip glm-pd-decode)
mkdir -p $W/results/pd_gate_hcod
timeout 1700 python3 -I $W/workdoc/Mediatek_Ninja_workdoc/shared_folder/pd_gate.py http://$PX:10000 http://$PF:8000 http://$DC:7200 $W/results/pd_gate_hcod 0 120000 zai-org/GLM-5.2-FP8 1 10 2048 0 > $W/results/pd_gate_hcod/gate.log 2>&1
grep -E "^PROBE|^DPC|PD_GATE" $W/results/pd_gate_hcod/gate.log | cut -c1-200
grep -q PD_GATE_PASSED $W/results/pd_gate_hcod/gate.log || { echo "PD GATE NOT PASSED, stop"; exit 2; }
bash $W/client/run_agentx.sh 54 3600 > $W/client/bench_hcod.out 2>&1
R=$(ls -td $W/results/agentx-* | head -1); echo "result $R"; tail -6 $W/client/bench_hcod.out
/opt/w4a8-venv-doc/bin/python - $R/aiperf_artifacts/profile_export_aiperf.json <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
dur=d["benchmark_duration"]["avg"]; isl=d["total_isl"]["avg"]; osl=d["total_osl"]["avg"]; n=d["request_count"]["avg"]
itl=d["inter_token_latency"]; ttft=d["time_to_first_token"]
print("dur %.0f s requests %d errors %s"%(dur,n,d.get("error_request_count",{}).get("avg")))
print("total tok/s/chip %.1f  Mtok/$ %.2f  out tok/s %.1f"%((isl+osl)/dur/8,(isl+osl)/dur/8*3600/1.21/1e6,osl/dur))
print("TPOT p50 %.2f p90 %.2f p99 %.2f ms ; TTFT p50 %.2f p90 %.2f s"%(itl["p50"],itl["p90"],itl["p99"],ttft["p50"]/1000,ttft["p90"]/1000))
PY
