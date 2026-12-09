#!/usr/bin/env bash
# 1P1D prefill (P) on the zzl-np-tpuv7-8b slice (placeholder Job zzl-tpuv7-8b-job, exec mode like ../gke-script/
# deploy_glm.sh), env/glm52-p-r4.env (mirror of the D), then the toy proxy on P host 0 :8000 -> P :8100 -> D :8200.
#   bash deploy_p.sh            # stop old P, start P, wait ready + smoke, start proxy
#   NO_WAIT=1 bash deploy_p.sh  # start P only
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source /zzlfs/mtk/gke-script/common.sh >/dev/null 2>&1   # kubeconfig + kx (container zzl-container)
ENV_FILE=${ENV_FILE:-$HERE/env/glm52-p-r4.env}
P_PORT=${P_PORT:-8100}; PROXY_PORT=${PROXY_PORT:-8000}
pods=$(kubectl get pods -l job-name=zzl-tpuv7-8b-job --no-headers | awk '$3=="Running"{print $1}')
H0=$(echo "$pods" | grep -- '-0-' | head -1); H1=$(echo "$pods" | grep -- '-1-' | head -1)
H0_IP=$(kubectl get pod $H0 -o jsonpath='{.status.podIP}'); H1_IP=$(kubectl get pod $H1 -o jsonpath='{.status.podIP}')
D_IP=${D_IP:-$(kubectl get pods -o wide --no-headers | awk '/^glm52-d-0-/ && $3=="Running"{print $6; exit}')}
STAMP=$(date -u +%m%d-%H%M)
echo "P h0=$H0 ($H0_IP) h1=$H1 ($H1_IP)  D=$D_IP:8200  env=$ENV_FILE"
for p in $H0 $H1; do kx $p "pkill -f '[t]oy_proxy_server' ; bash /zzlfs/mtk/gke-script/pod_stop.sh" 2>&1 | tail -1; done
sleep 30
i=0; for p in $H0 $H1; do ip=$H0_IP; [[ $i == 1 ]] && ip=$H1_IP
  log=/zzlfs/mtk/logs/glm-p-h$i-$STAMP.log
  kx $p "cd /tmp; umask 0000; env ${VARS:-} INDEX=$i HEAD_IP=$H0_IP POD_IP=$ip setsid nohup bash $HERE/pod_glm.sh $ENV_FILE > $log 2>&1 < /dev/null &"
  echo "h$i -> $p log=$log"; [[ $i == 0 ]] && sleep 20; i=$((i + 1))
done
[[ "${NO_WAIT:-0}" == 1 ]] && exit 0
L0=/zzlfs/mtk/logs/glm-p-h0-$STAMP.log
until grep -q "Application startup complete" $L0 2>/dev/null; do
  if grep -qE "Traceback|EngineCore failed|RuntimeUnexpectedCoreHalt|SLICE_FAILURE" /zzlfs/mtk/logs/glm-p-h*-$STAMP.log 2>/dev/null; then
    echo "P FAIL $(date -u +%T)"; grep -hE "Error:|ValueError|AssertionError|SLICE_FAILURE" /zzlfs/mtk/logs/glm-p-h*-$STAMP.log | grep -vE "404|robot" | sort -u | head -5 | cut -c1-300; exit 1; fi
  sleep 30; done
echo "P READY $(date -u +%T)"
kx $H0 "curl -s -m 600 localhost:$P_PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"zai-org/GLM-5.2-FP8\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":200,\"temperature\":0}' | head -c 400; echo"
kx $H0 "cd /zzlfs/mtk/vllm-torchtpu-1p1d; setsid nohup /zzlfs/mtk/.venv/bin/python examples/disagg/toy_proxy_server.py --host 0.0.0.0 --port $PROXY_PORT --prefiller-hosts $H0_IP --prefiller-ports $P_PORT --decoder-hosts $D_IP --decoder-ports 8200 > /zzlfs/mtk/logs/glm-proxy-$STAMP.log 2>&1 < /dev/null &"
sleep 10
echo "proxy: http://$H0_IP:$PROXY_PORT  (log /zzlfs/mtk/logs/glm-proxy-$STAMP.log)"
kx $H0 "curl -s -m 600 localhost:$PROXY_PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"zai-org/GLM-5.2-FP8\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":200,\"temperature\":0}' | head -c 400; echo"
