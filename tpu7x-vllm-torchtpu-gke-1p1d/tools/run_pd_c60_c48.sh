#!/usr/bin/env bash
# 12-09: restart P (900 GiB, short-first) and D (600 GiB, fine prefix, golden AL) with --xla_tpu_dvfs_p_state=7 (now in
# both envs), proxy with append-only direct-to-D, then AgentX c60 3600 s and c48 3600 s.
set -uo pipefail
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1
cd /zzlfs/mtk/gke-script-1p1d
LOG=/zzlfs/mtk/logs/chain-dvfs.out; exec > >(tee -a $LOG) 2>&1
echo "== start $(date -u +%T)"
PODS=$(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '$3=="Running"{print $1}' | tr '\n' ' ')
# P (and D) are already starting (P: glm-p-h0-1209-1040.log). Guard only in the compile phase, before offload registration.
guard_wait_p() {
  local L=$(ls -t /zzlfs/mtk/logs/glm-p-h0-*.log | head -1); echo "watching P log $L"
  for i in $(seq 720); do
    for p in $PODS; do st=$(kubectl get pod $p --no-headers | awk '{print $3}'); [[ "$st" != Running ]] && { echo "P pod $p -> $st"; return 2; }; done
    grep -q "Application startup complete" $L && return 0
    grep -qE "Traceback|EngineCore failed" $L && { echo "P error"; grep -E "Error" $L | tail -2 | cut -c1-200; return 2; }
    if grep -qE "Compiling FX graph|Replayed range|Deferred precompile" $L && ! grep -q "blocking KVCacheStore" $L; then
      for p in $PODS; do a=$(kx $p 'free -g | awk "/Mem/{print \$7}"' 2>/dev/null); if [[ -n "$a" && "$a" -lt 470 ]]; then echo "P compile-phase avail ${a}G < 470G on $p: stop before offload registration $(date -u +%T)"; for q in $PODS; do kx $q "bash /zzlfs/mtk/gke-script/pod_stop.sh" >/dev/null 2>&1; done; return 3; fi; done
    fi
    sleep 10
  done
  return 2
}
NO_WAIT=1 VARS="P_OFFLOAD_GB=800 P_SHORT_FIRST=2048 P_SHORT_MAX_WAIT_S=30" bash deploy_p.sh > /zzlfs/mtk/logs/deploy-p-dvfs3.out 2>&1; cat /zzlfs/mtk/logs/deploy-p-dvfs3.out | tail -3; sleep 30
guard_wait_p; rc=$?
if [[ $rc == 3 ]]; then echo "== P retry $(date -u +%T)"; sleep 60; NO_WAIT=1 VARS="P_OFFLOAD_GB=800 P_SHORT_FIRST=2048 P_SHORT_MAX_WAIT_S=30" bash deploy_p.sh > /zzlfs/mtk/logs/deploy-p-dvfs2.out 2>&1; sleep 30; guard_wait_p; rc=$?; fi
[[ $rc == 0 ]] || { echo "P FAILED rc=$rc"; exit 1; }
PL0=$(ls -t /zzlfs/mtk/logs/glm-p-h0-*.log | head -1); echo "P ready $(date -u +%T): $(grep -m1 -o 'dvfs_p_state=[0-9]' $PL0) $(grep -m1 -o 'capacity=[0-9]* kernel blocks' $PL0)"
for p in $(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '$3=="Running"{print $1}'); do echo "  $p: $(kx $p 'free -g | awk "/Mem/{print \"used\",\$3,\"avail\",\$7}"')"; done
for i in $(seq 540); do r=$(kubectl get pods -l job-name=glm52-d,batch.kubernetes.io/job-completion-index=0 -o jsonpath='{.items[0].status.containerStatuses[0].ready}'); [[ "$r" == true ]] && break; st=$(kubectl get pods -l job-name=glm52-d --no-headers | awk '$3!="Running"' | wc -l); [[ $st -gt 0 ]] && { echo "D pod not Running"; kubectl get pods -l job-name=glm52-d --no-headers; exit 1; }; sleep 10; done
[[ "$r" == true ]] || { echo "D not ready"; exit 1; }
D_IP=$(kubectl get pods -o wide --no-headers | awk '/^glm52-d-0-/ && $3=="Running"{print $6; exit}')
DL=$(ls -t /zzlfs/mtk/logs/glm-d-h0-*.log | head -1); echo "D ready $(date -u +%T) ip=$D_IP: $(grep -m1 -o 'dvfs_p_state=[0-9]' $DL) $(grep -m1 -o 'capacity=[0-9]* kernel blocks' $DL) fine=$(grep -c 'DCP fine-grained prefix hits' $DL)"
for p in $(kubectl get pods -l job-name=glm52-d --no-headers | awk '$3=="Running"{print $1}'); do echo "  $p: $(kubectl exec $p -c vllm -- sh -c 'free -g | awk "/Mem/{print \"used\",\$3,\"avail\",\$7}"')"; done
H0=$(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '/-0-/ && $3=="Running"{print $1}'); H0_IP=$(kubectl get pod $H0 -o jsonpath='{.status.podIP}')
kx $H0 "pkill -f '[t]oy_proxy_server'"; sleep 2
PL=/zzlfs/mtk/logs/glm-proxy-dvfs-$(date -u +%m%d-%H%M).log; echo $PL > /tmp/cur_proxy_log
kx $H0 "cd /zzlfs/mtk/vllm-torchtpu-1p1d; PROXY_DIRECT_D_TOKENS=4096 PROXY_DIRECT_D_ALIGN_TOKENS=256 PROXY_DIRECT_D_CAPACITY_CHUNKS=40000 PROXY_DIRECT_D_APPEND_ONLY=1 PROXY_DIRECT_D_MAX_IDLE_S=15 setsid nohup /zzlfs/mtk/.venv/bin/python examples/disagg/toy_proxy_server.py --host 0.0.0.0 --port 8000 --prefiller-hosts $H0_IP --prefiller-ports 8100 --decoder-hosts $D_IP --decoder-ports 8200 > $PL 2>&1 < /dev/null &"; sleep 10
kubectl exec dsv41-bench -- timeout 900 python3.12 /tmp/smoke_direct.py http://$H0_IP:8000 | cut -c1-120 || { echo "SMOKE FAILED"; exit 1; }
grep "PERF PROXY route" $PL | tail -1 | cut -c60-200
ALLPODS="$(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '$3=="Running"{print $1}' | tr '\n' ' ') $(kubectl get pods -l job-name=glm52-d --no-headers | awk '$3=="Running"{print $1}' | tr '\n' ' ')"
for C in 60 48; do
  cd /zzlfs/mtk/gke-script
  for i in $(seq 60); do kubectl exec dsv41-bench -- curl -sf -m 5 http://$H0_IP:8000/v1/models >/dev/null && break; sleep 10; done
  OUT=$(URL=http://$H0_IP:8000 bash k8s/run_agentx_k8s.sh 1p1d-tp16-dvfs-off800-directd-c$C-3600 $C 0 3600 2>&1 | tail -1); echo "$OUT"
  R=$(echo "$OUT" | grep -o '/zzlfs/mtk/results/[^ ]*' | head -1 | xargs -r dirname); [[ -n "$R" ]] || { echo "bench did not start"; exit 1; }
  echo $R > /tmp/cur_result; echo $C > /tmp/cur_conc
  until [ -f $R/summary.md ]; do
    grep -qE "Traceback|\] ERROR|FATAL" $R/client.log 2>/dev/null && { echo "CLIENT FAIL c$C"; tail -3 $R/client.log; break; }
    for p in $ALLPODS; do st=$(kubectl get pod $p --no-headers | awk '{print $3}'); [[ "$st" != Running ]] && { echo "pod $p -> $st during c$C"; exit 1; }; done
    sleep 60
  done
  echo "== c$C 3600 s done $(date -u +%T)"; tail -1 $R/summary.md
  python3 - $R/conc_$C/aiperf_artifacts/profile_export.jsonl <<'PY'
import json,sys
t=[];i=[];xs=[]
for l in open(sys.argv[1]):
    d=json.loads(l); m=d['metrics']
    if d['metadata'].get('benchmark_phase')!='profiling': continue
    if 'time_to_first_token' in m: t.append(m['time_to_first_token']['value'])
    if 'inter_token_latency' in m: i.append(m['inter_token_latency']['value'])
    isl=m.get('input_sequence_length',{}).get('value'); c=m.get('usage_prompt_cache_read_tokens',{}).get('value')
    if isl and c is not None and isl-c>1: xs.append(isl-c)
t.sort(); i.sort(); xs.sort(); p=lambda a,q: a[min(len(a)-1,int(len(a)*q))]
print('P90 TTFT %.1f s, P90 TPOT %.1f ms (interactivity %.1f) | p50 TTFT %.2f s, TPOT %.1f ms | n=%d'%(p(t,.9)/1000,p(i,.9),1000/p(i,.9),p(t,.5)/1000,p(i,.5),len(t)))
if xs: print('D recompute n %d p50 %d p90 %d >8K %d total %.1fM'%(len(xs),p(xs,.5),p(xs,.9),sum(1 for x in xs if x>8192),sum(xs)/1e6))
PY
  grep "PERF PROXY route" $(cat /tmp/cur_proxy_log) | tail -1 | grep -oE "direct_total=[0-9]+ via_prefill_total=[0-9]+"
  sleep 120
done
echo "== chain done $(date -u +%T)"
