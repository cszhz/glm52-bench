#!/usr/bin/env bash
# Redeploy the TP16 x DCP16 1P1D (D: env/glm52-d-r4.env via k8s/glm52-d.yaml, P: env/glm52-p-r4.env) and run AgentX c32 900 s.
#   TAG=<result tag> P_VARS="P_OFFLOAD_GB=0" D_ONLY=0 bash tools/run_tp16_pd.sh
set -uo pipefail
cd /zzlfs/mtk/gke-script-1p1d; source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1
TAG=${TAG:?}; LOG=/zzlfs/mtk/logs/run-$TAG.out; : > $LOG
YAML=${YAML:-$PWD/k8s/glm52-d.yaml}
if [[ -n "${D_ENVS:-}" ]]; then   # e.g. D_ENVS="D_MTP_TOKENS=5": prefixed to the D pods' pod_glm.sh call
  sed "s|bash /zzlfs/mtk/gke-script-1p1d/pod_glm.sh|env $D_ENVS bash /zzlfs/mtk/gke-script-1p1d/pod_glm.sh|" $YAML > /tmp/glm52-d-$TAG.yaml; YAML=/tmp/glm52-d-$TAG.yaml
fi
YAML=$YAML bash deploy_d.sh >> $LOG 2>&1 &
DPID=$!
OLD_D=$(kubectl get pods -l job-name=glm52-d -o jsonpath='{.items[*].metadata.name}')   # 12-08: wait for NEW pods, not the old ones
for i in $(seq 180); do ip=$(kubectl get pods -o wide --no-headers | awk -v old=" $OLD_D " '/^glm52-d-0-/ && $3=="Running" && index(old, " "$1" ")==0 {print $6; exit}'); n=$(kubectl get pods -l job-name=glm52-d --no-headers 2>/dev/null | awk -v old=" $OLD_D " '$3=="Running" && index(old, " "$1" ")==0' | wc -l); [[ $n == 2 && -n $ip ]] && break; sleep 10; done
[[ -n "$ip" ]] || { echo "new D pods not Running"; exit 1; }
echo "D_IP=$ip"
if [[ "${D_ONLY:-0}" != 1 ]]; then
  VARS="${P_VARS:-}" D_IP=$ip ENV_FILE=$PWD/env/glm52-p-r4.env bash deploy_p.sh > /zzlfs/mtk/logs/deploy-p-$TAG.out 2>&1
  grep -q "P READY" /zzlfs/mtk/logs/deploy-p-$TAG.out || { echo "P FAIL"; tail -5 /zzlfs/mtk/logs/deploy-p-$TAG.out; exit 1; }
else
  # P stays; restart only the proxy toward the new D
  H0=$(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '$3=="Running" && /-0-/{print $1}'); H0_IP=$(kubectl get pod $H0 -o jsonpath='{.status.podIP}')
  kx $H0 "pkill -f '[t]oy_proxy_server'"; sleep 2
  kx $H0 "cd /zzlfs/mtk/vllm-torchtpu-1p1d; setsid nohup /zzlfs/mtk/.venv/bin/python examples/disagg/toy_proxy_server.py --host 0.0.0.0 --port 8000 --prefiller-hosts $H0_IP --prefiller-ports 8100 --decoder-hosts $ip --decoder-ports 8200 > /zzlfs/mtk/logs/glm-proxy-$TAG.log 2>&1 < /dev/null &"
fi
wait $DPID; grep -E "READY|ERROR|TIMEOUT" $LOG | head -3; grep -q READY $LOG || { echo "D FAIL"; tail -20 $LOG; exit 1; }
DL=$(ls -t /zzlfs/mtk/logs/glm-d-h0-*.log | head -1); echo "D log $DL prefix-aware-unavailable=$(grep -c 'Prefix-aware Stage-3 loads are unavailable' $DL)"
H0=$(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '$3=="Running" && /-0-/{print $1}'); H0_IP=$(kubectl get pod $H0 -o jsonpath='{.status.podIP}')
kx $H0 "curl -s -m 600 localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"zai-org/GLM-5.2-FP8\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":300,\"temperature\":0}'" | head -c 200; echo
cd /zzlfs/mtk/gke-script; OUT=$(URL=http://$H0_IP:8000 bash k8s/run_agentx_k8s.sh $TAG 32 0 900 2>&1 | tail -1); echo "$OUT"
R=$(echo "$OUT" | grep -o '/zzlfs/mtk/results/[^ ]*' | head -1 | xargs -r dirname); [[ -n "$R" ]] || { echo "bench did not start: $OUT"; exit 1; }   # 12-08: an empty R looped 7 h
until [ -f $R/summary.md ]; do if grep -qE "Traceback|\] ERROR" $R/client.log 2>/dev/null; then echo CLIENT FAIL; tail -3 $R/client.log; exit 1; fi; sleep 60; done
date -u +%T; tail -1 $R/summary.md
python3 - $R/conc_32/aiperf_artifacts/profile_export_aiperf.json $DL <<'PY'
import json,sys,re
j=json.load(open(sys.argv[1]))
for k in ('inter_token_latency','time_to_first_token'):
    v=j.get(k); print(k,{x:round(v[x],2) for x in ('avg','p50','p90','p99')})
g=r=n=0; acc=[]
for l in open(sys.argv[2]):
    m=re.search(r'generation throughput: ([\d.]+) tokens/s, Running: (\d+)',l)
    if m and int(m[2])>0: g+=float(m[1]); r+=int(m[2]); n+=1
    m=re.search(r'Mean acceptance length: ([\d.]+)',l)
    if m: acc.append(float(m[1]))
if n: print('D: avg running %.1f, gen %.0f tok/s, %.1f ms/token/seq, mean acceptance %.2f'%(r/n,g/n,1000*r/g,sum(acc[-60:])/max(1,len(acc[-60:]))))
PY
