#!/usr/bin/env bash
# Wait for P/D ready, start AgentX c54, profile D (5 s) and P (10 s) ~8 min into the measured phase, stop the client.
set -u
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1
W=/zzlfs/mtk/w4a8
ip() { kubectl get pod -n w4a8 "$1" -o jsonpath='{.status.podIP}'; }
sleep 90
P=$(ls -t $W/logs/prefill-*.log | head -1); D=$(ls -t $W/logs/decode-*.log | head -1); echo "logs $P $D"
until grep -q "Application startup complete" $P && grep -q "Application startup complete" $D; do
  grep -qE "EngineCore failed|Engine core initialization failed|Segmentation fault|Killed|UserFatal" $P $D && { echo "SERVER FAIL $(date -u +%T)"; exit 1; }
  sleep 30
done
echo "P/D ready $(date -u +%T)"; sleep 60
PI=$(ip glm-pd-prefill); DI=$(ip glm-pd-decode)
setsid bash $W/client/run_agentx.sh 54 3600 > /tmp/w4a8_prof_bench.out 2>&1 &
CPID=$!; echo "client pgid $CPID $(date -u +%T)"
sleep 30; R=$(ls -td $W/results/agentx-* | head -1); echo "result dir $R"
until grep -q "Phase profiling (profiling) started" $R/client.log 2>/dev/null; do sleep 30; done
echo "profiling phase started $(date -u +%T)"; sleep 480
echo "== D profile start $(date -u +%T)"; curl -s -m 600 -X POST http://$DI:7200/start_profile; sleep 5; curl -s -m 1800 -X POST http://$DI:7200/stop_profile; echo " D stop $(date -u +%T)"
echo "== P profile start $(date -u +%T)"; curl -s -m 600 -X POST http://$PI:8000/start_profile; sleep 10; curl -s -m 1800 -X POST http://$PI:8000/stop_profile; echo " P stop $(date -u +%T)"
bash $W/client/report.sh 2>&1 | tail -1
kill -TERM -$CPID 2>/dev/null; sleep 15; kill -KILL -$CPID 2>/dev/null; echo "client stopped $(date -u +%T)"
find $W/prof -type f -newer $R/client.log | head -40; du -sh $W/prof/*
