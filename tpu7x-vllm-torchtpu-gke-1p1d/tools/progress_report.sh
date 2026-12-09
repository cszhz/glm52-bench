date -u +%T
R=$(cat /tmp/cur_result 2>/dev/null); PL=$(cat /tmp/cur_proxy_log)
[ -n "$R" ] && grep -E "Phase" $R/client.log | tail -1 | cut -c1-150
[ -f "$R/summary.md" ] && tail -1 $R/summary.md
grep "PERF PROXY route" $PL | tail -1 | grep -oE "direct_total=[0-9]+ via_prefill_total=[0-9]+"
L=$(ls -t /zzlfs/mtk/logs/glm-p-h0-*.log | head -1); grep "Engine 000" $L | tail -1 | grep -oE "Avg prompt throughput: [0-9.]+|Waiting: [0-9]+" | tr '\n' ' '; echo "(P)"
D=$(ls -t /zzlfs/mtk/logs/glm-d-h0-*.log | head -1); grep "Engine 000" $D | tail -1 | grep -oE "Avg prompt throughput: [0-9.]+|generation throughput: [0-9.]+|Running: [0-9]+|Waiting: [0-9]+" | tr '\n' ' '; echo "(D)"
echo "D min avail: $(awk '{print $2; print $3}' /zzlfs/mtk/logs/memlog-c60-fine.txt 2>/dev/null | tr -d a | sort -n | head -1) GB"
grep -E "Traceback|Error:" $D | grep -v "404\|robot" | tail -1 | cut -c1-150
cat /tmp/claude-2044751055/-home-zzl-google-com/ebf9ed87-4cdb-4747-a7f6-349d1463d478/tasks/bwv6do1vq.output | grep -E "FAIL|pod .* ->" | head -2
F=$(cat /tmp/cur_result)/conc_$(cat /tmp/cur_conc 2>/dev/null || echo 60)/aiperf_artifacts/profile_export.jsonl
[ -f $F ] && python3 - $F <<'PY'
import json,sys
t=[];i=[]
for l in open(sys.argv[1]):
    d=json.loads(l); m=d['metrics']
    if d['metadata'].get('benchmark_phase')!='profiling': continue
    if 'time_to_first_token' in m: t.append(m['time_to_first_token']['value'])
    if 'inter_token_latency' in m: i.append(m['inter_token_latency']['value'])
if t and i:
    t.sort(); i.sort(); p=lambda a,q: a[min(len(a)-1,int(len(a)*q))]
    print('P90: TTFT %.1f s, TPOT %.1f ms (interactivity %.1f) | p50 TTFT %.1f s TPOT %.1f ms | n=%d'%(p(t,.9)/1000,p(i,.9),1000/p(i,.9),p(t,.5)/1000,p(i,.5),len(t)))
PY
