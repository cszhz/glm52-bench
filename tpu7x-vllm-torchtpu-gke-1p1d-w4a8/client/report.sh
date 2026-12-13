#!/usr/bin/env bash
# progress snapshot for the w4a8 run: pods, P/D queues + memory, client phase, P90 TTFT / TPOT so far
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1
date -u +%T; kubectl get pods -n w4a8 --no-headers
for r in prefill:8000 decode:7200; do ip=$(kubectl get pod -n w4a8 glm-pd-${r%%:*} -o jsonpath='{.status.podIP}'); echo "$r $(curl -s -m 5 http://$ip:${r##*:}/metrics | grep -E '^vllm:num_requests_(running|waiting)\{' | awk '{printf "%s=%s ", $1, $2}' | sed -E 's/vllm:num_requests_//g; s/\{[^}]*\}//g')"; done
for f in $(ls -t /zzlfs/mtk/w4a8/logs/prefill-*.log | head -1) $(ls -t /zzlfs/mtk/w4a8/logs/decode-*.log | head -1); do echo "$(basename $f) fatal=$(grep -cE 'EngineCore failed|Segmentation|Killed' $f) $(grep host_memory $f | tail -1 | grep -oE 'cgroup [0-9.]+ GiB|anon [0-9.]+' | tr '\n' ' ')"; done
R=$(ls -td /zzlfs/mtk/w4a8/results/agentx-* | head -1); echo "$R"
tail -c 8000 $R/client.log | tr '\r' '\n' | grep -E "progress|ERROR|Phase|tok/s/chip|Mtok|interactivity|TTFT|requests " | tail -3 | cut -c1-200
python3 - $R/aiperf_artifacts/profile_export.jsonl <<'PY'
import json,sys
t=[];i=[];o=0
for l in open(sys.argv[1]):
    d=json.loads(l); m=d['metrics']
    if d['metadata'].get('benchmark_phase')!='profiling': continue
    if 'time_to_first_token' in m: t.append(m['time_to_first_token']['value'])
    if 'inter_token_latency' in m: i.append(m['inter_token_latency']['value'])
    o+=m.get('output_sequence_length',{}).get('value',0) or 0
if t and i:
    t.sort(); i.sort(); p=lambda a,q: a[min(len(a)-1,int(len(a)*q))]
    print('P90 TTFT %.1f s, P90 TPOT %.1f ms (interactivity %.1f) | p50 TTFT %.2f s, TPOT %.1f ms | n=%d out_tokens=%d'%(p(t,.9)/1000,p(i,.9),1000/p(i,.9),p(t,.5)/1000,p(i,.5),len(t),o))
else: print('profiling n=%d'%len(t))
PY
