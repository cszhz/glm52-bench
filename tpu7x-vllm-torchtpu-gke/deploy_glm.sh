#!/usr/bin/env bash
# GLM-5.2 两机部署（开发机上跑）：
#   bash deploy_glm.sh [env 文件，默认 env/glm52-dp16.env]
#   SKIP_PREP=1 / NO_WAIT=1 可跳过对应步骤；VARS="A=1 B=2" 把额外环境变量带给 pod_glm.sh（同 vm-script/start.sh）
# 1. prep 两个 pod（/dev/shm、NFS、python3.12，已做过会跳过）
# 2. 停掉两台上的 vLLM / toy proxy；去掉 P0 的 llm-d 标签（llm-d 的 1P1D 因此失效）
# 3. 先起 h0（TCPStore / DP 地址在它上面），再起 h1
# 4. 等 h0 /health（两台的 DP rank 全部就绪才会返回 200），冒烟
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"
ENV_FILE=$(readlink -f "${1:-$HERE/env/glm52-dp16.env}")
mkdir -p "$LOG_DIR"
H0=$(host_pod 0); H1=$(host_pod 1)
[[ -n "$H0" && -n "$H1" ]] || { echo "pods not found"; exit 1; }
H0_IP=$(pod_ip "$H0"); H1_IP=$(pod_ip "$H1")
# 先拿到 HEAD_IP 再 source：offload env 在 source 时就要 HEAD_IP（store_server_ip）
HEAD_IP=$H0_IP source "$ENV_FILE"
echo "h0=$H0 ($H0_IP)  h1=$H1 ($H1_IP)  env=$ENV_FILE"

if [[ "${SKIP_PREP:-0}" != 1 ]]; then bash "$PREP" p0 p1 || exit 1; fi

kubectl -n "$NS" label pod "$H0" llm-d.ai/guide- llm-d.ai/role- >/dev/null 2>&1 || true
for p in "$H0" "$H1"; do kx "$p" "bash $GKE_DIR/pod_stop.sh" & done; wait

T=$(date +%m%d-%H%M)
for i in 0 1; do
  pod=$H0; [[ $i == 1 ]] && pod=$H1
  ip=$H0_IP; [[ $i == 1 ]] && ip=$H1_IP
  log=$LOG_DIR/glm-h$i-$T.log
  # 用 ; 不用 &&：& 只作用在最后一条命令上，否则后台子 shell 占着 exec 的输出流，kubectl exec 不返回
  kx "$pod" "cd /tmp; umask 0000; env ${VARS:-} INDEX=$i HEAD_IP=$H0_IP POD_IP=$ip setsid nohup bash $GKE_DIR/pod_glm.sh $ENV_FILE > $log 2>&1 < /dev/null &"
  echo "h$i -> $pod log=$log"
  [[ $i == 0 ]] && sleep 20
done
echo "$T" > "$LOG_DIR/glm-last-T"
[[ "${NO_WAIT:-0}" == 1 ]] && exit 0
bash "$HERE/wait_glm.sh" && bash "$HERE/smoke_glm.sh"
