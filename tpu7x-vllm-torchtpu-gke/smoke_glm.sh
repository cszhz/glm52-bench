#!/usr/bin/env bash
# 冒烟：/v1/models + 一条 chat 请求（从 h0 pod 里打 localhost）。
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/common.sh"; source "${ENV_FILE:-$HERE/env/glm52-dp16.env}"
H0=$(host_pod 0)
kx "$H0" "curl -s localhost:$PORT/v1/models | head -c 300; echo; curl -s -m 600 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer briefly.\"}],\"max_tokens\":64,\"temperature\":0}'; echo"
echo "API: http://$(pod_ip "$H0"):$PORT  (VPC 内可直接访问)"
