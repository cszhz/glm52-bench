#!/usr/bin/env bash
# GLM-5.2 AgentX 1P1D proxy (examples/disagg/toy_proxy_server.py) on P host 0, :8000 -> P :8100 -> D :8200.
# Append-only cached turns (an earlier prompt end that finished on D <= 15 s ago, <= 4096 new tokens) go straight to D,
# which prefills them itself with 256-token prefix hits (d.env: TPU_RAIDEN_CONSUMER_FINE_PREFIX=1); everything else
# goes P -> D. D hits are modelled at 256 tokens over 40000 x 1 KiB prompt chunks.
#   P_HOST=<P host0 ip> D_HOST=<D host0 ip> bash proxy.sh
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
export PROXY_DIRECT_D_TOKENS=${PROXY_DIRECT_D_TOKENS:-4096}
export PROXY_DIRECT_D_ALIGN_TOKENS=${PROXY_DIRECT_D_ALIGN_TOKENS:-256}
export PROXY_DIRECT_D_CAPACITY_CHUNKS=${PROXY_DIRECT_D_CAPACITY_CHUNKS:-40000}
export PROXY_DIRECT_D_APPEND_ONLY=${PROXY_DIRECT_D_APPEND_ONLY:-1}
export PROXY_DIRECT_D_MAX_IDLE_S=${PROXY_DIRECT_D_MAX_IDLE_S:-15}
exec python examples/disagg/toy_proxy_server.py --host 0.0.0.0 --port 8000 \
  --prefiller-hosts "${P_HOST:?}" --prefiller-ports 8100 --decoder-hosts "${D_HOST:?}" --decoder-ports 8200
