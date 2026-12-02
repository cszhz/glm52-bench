#!/usr/bin/env bash
# 两台的 pod、进程数、/health、最新日志尾部。TAIL=N 控制行数。
source "$(dirname "$0")/common.sh"
T=$(cat "$LOG_DIR/glm-last-T" 2>/dev/null)
for i in 0 1; do
  p=$(host_pod $i)
  echo "== h$i $p $(pod_ip "$p")"
  kx "$p" "echo \"  vllm_procs=\$(ps -eo stat=,args= | grep -vE '^Z' | grep -cE '[v]llm serve|[V]LLM::') shm=\$(df -h --output=used,size /dev/shm | tail -1 | xargs) mem_avail=\$(free -g | awk '/Mem/{print \$7}')G disk=\$(df -h --output=pcent / | tail -1 | xargs)\""
  [[ $i == 0 ]] && kx "$p" "echo \"  health=\$(curl -s -m 3 -o /dev/null -w %{http_code} localhost:8000/health)\""
  [[ -n "$T" ]] && tail -n "${TAIL:-3}" "$LOG_DIR/glm-h$i-$T.log" 2>/dev/null | cut -c1-200 | sed 's/^/    /'
done
