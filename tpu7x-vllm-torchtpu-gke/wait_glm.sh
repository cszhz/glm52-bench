#!/usr/bin/env bash
# 等 h0 的 /health 返回 200（两台的 16 个 DP rank 都就绪），或任一台日志出现致命错误 / 进程退出。
set -uo pipefail
source "$(dirname "$0")/common.sh"
T=$(cat "$LOG_DIR/glm-last-T"); H0=$(host_pod 0); H1=$(host_pod 1)
FATAL="EngineDeadError|Engine core initialization failed|initialization failed|RuntimeError:|ValueError:|NameError|ModuleNotFoundError|Traceback \(most recent call last\)"
for i in $(seq ${WAIT_ITERS:-1080}); do
  code=$(kx "$H0" "curl -s -m 5 -o /dev/null -w %{http_code} localhost:${PORT:-8000}/health" 2>/dev/null)
  [[ "$code" == 200 ]] && { echo "READY $(date +%T)"; exit 0; }
  for h in 0 1; do
    log=$LOG_DIR/glm-h$h-$T.log
    if grep -qE "$FATAL" "$log" 2>/dev/null; then
      echo "ERROR $(date +%T) h$h log=$log"; grep -hE "Error|error:|failed" "$log" | grep -v 404 | head -10 | cut -c1-300; exit 1
    fi
  done
  for p in "$H0" "$H1"; do
    n=$(kx "$p" "ps -eo stat=,args= | grep -vE '^Z' | grep -cE '[v]llm serve|[V]LLM::'" 2>/dev/null)
    [[ "${n:-0}" == 0 ]] && { echo "ERROR $(date +%T): no vllm process on $p"; tail -5 "$LOG_DIR"/glm-h*-"$T".log | cut -c1-300; exit 1; }
  done
  (( i % 6 == 1 )) && echo "$(date +%T) waiting (health=$code) h0: $(tail -1 "$LOG_DIR/glm-h0-$T.log" | cut -c1-140)"
  sleep 10
done
echo TIMEOUT; exit 2
