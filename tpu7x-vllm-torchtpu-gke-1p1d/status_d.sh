#!/usr/bin/env bash
# D pods, /health, and the tail of each host's log. TAIL=N sets the number of lines.
source "$(dirname "$0")/common.sh"
kubectl -n "$NS" get pods -l job-name=$D_JOB -o wide
for i in 0 1; do
  p=$(d_pod $i); [[ -n "$p" ]] || { echo "== h$i: no pod"; continue; }
  echo "== h$i $p $(pod_ip "$p")"
  [[ $i == 0 ]] && kx "$p" "echo \"  health=\$(curl -s -m 3 -o /dev/null -w %{http_code} localhost:$D_PORT/health)\"" 2>/dev/null
  log=$(ls -t "$LOG_DIR"/glm-d-h$i-*.log 2>/dev/null | head -1)
  [[ -n "$log" ]] && { echo "  log=$log"; tail -n "${TAIL:-3}" "$log" | cut -c1-200 | sed 's/^/    /'; }
done
