#!/usr/bin/env bash
# 在 pod 主容器里停掉所有 vLLM（GLM 或之前的 DSv4.1）、残留 worker 和 toy proxy，等 /dev/vfio 释放。
# 匹配模式只在本文件里，不会误杀调用者。
sel() { ps -eo pid,args | awk '/[.]venv(-[a-z]+)?\/bin\/vllm serve|VLLM::|resource_tracker import main|pod_glm[.]sh|start_1p1d_epic[.]sh|pod_start[.]sh|toy_proxy_server[.]py/ {print $1}'; }
pids=$(sel); [ -n "$pids" ] && kill $pids 2>/dev/null
for i in $(seq 40); do n=$(lsof /dev/vfio/* 2>/dev/null | awk 'NR>1' | wc -l); [ "$n" = 0 ] && break; sleep 3; done
pids=$(sel); [ -n "$pids" ] && kill -9 $pids 2>/dev/null
sleep 2
if [ -z "$(sel)" ]; then
  find /dev/shm -maxdepth 1 \( -name 'psm_*' -o -name 'vllm_engram_*' \) -delete 2>/dev/null
fi
echo "$(hostname): vfio holders=$(lsof /dev/vfio/* 2>/dev/null | awk 'NR>1' | wc -l) shm_used=$(df -h --output=used /dev/shm | tail -1 | xargs)"
