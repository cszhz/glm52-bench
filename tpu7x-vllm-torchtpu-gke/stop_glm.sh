#!/usr/bin/env bash
# 停掉两台上的 vLLM，pod 本身不动。
source "$(dirname "$0")/common.sh"
for i in 0 1; do kx "$(host_pod $i)" "bash $GKE_DIR/pod_stop.sh" & done; wait
