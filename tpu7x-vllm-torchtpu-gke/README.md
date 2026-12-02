# GLM-5.2-FP8 on GKE — TPU7x 2x2x2, vllm-torchtpu

Serving and AgentX benchmark scripts for `GLM-5.2-FP8` on one GKE TPU7x 2x2x2 slice
(2 hosts × 4 chips = 8 chips / 16 devices), one vLLM instance across both hosts
(`--nnodes 2`, `TPU_MULTIHOST_BACKEND=mp`).

| | |
|---|---|
| stack | vllm-torchtpu (branch `cszhz/glm52`), vLLM v0.34, torch-tpu 0.3.0, libtpu 0.0.53.2, JAX 0.11.2 |
| layouts | `env/glm52-dp16.env` TP1 × DP16 + EP (nightly) · `env/glm52-ax2.env` TP16 × DCP8 + EP16 + MTP3 (AgentX c1–c16) · `env/glm52-ax2-dcp16.env` TP16 × DCP16 + flat EP16 (AgentX c32/c48, latest) |
| benchmark | official InferenceX AgentX client (`agentx_client.sh`), 3600 s, `--fast 0`, `glm5.2` trace corpus, GSM8K probe |

## Layout

| path | what |
|---|---|
| `common.sh` | shared variables and kubectl helpers (`host_pod`, `pod_ip`, `kx`); sourced on the dev box |
| `pod_glm.sh` | starts `vllm serve` on one host: `INDEX=0\|1 HEAD_IP=<h0 IP> bash pod_glm.sh <env>` |
| `pod_stop.sh` | stops every vLLM process on a host and waits for `/dev/vfio` to free |
| `deploy_glm.sh` + `stop/status/wait/smoke_glm.sh` | **exec mode**: start the server inside two already-running TPU pods via `kubectl exec` |
| `k8s/deploy_glm_k8s.sh`, `k8s/undeploy_glm_k8s.sh`, `k8s/*.yaml` | **Job mode**: a high-priority Job (`priorityclass.yaml`) preempts the DWS placeholder pods on the slice; deleting it hands the nodes back |
| `k8s/run_agentx_k8s.sh` | AgentX benchmark with the official InferenceX client, run inside a bench pod: `bash k8s/run_agentx_k8s.sh <tag> 1,16` (`SVC=` picks the service) |
| `env/` | server configs (vLLM flags + env switches). Children source their parent, then override: `glm52-dp16` → `glm52-ax2` → `glm52-ax2-dcp16` |
| `probes/` | diagnostics: `ttft_probe.py` (cached-prefix TTFT vs context length), `hit_probe.py` (prefix-cache hit per request) |

## Before use

Site-specific values are placeholders or defaults you should override:

- `GOOGLE_CLOUD_PROJECT`, `MODEL_URI` (`gs://<bucket>/models/GLM-5.2-FP8`) — required, no default (`env/glm52-dp16.env`).
- `NFS_SERVER_IP` in `k8s/*.yaml` — the NFS / Filestore server that provides `/zzlfs` to the pods.
- `/zzlfs/...` paths (`CODE_DIR`, `VENV`, `TOKENIZER_DIR`, `MTK`, `GKE_DIR`) — the scripts must sit on storage the pods also mount.
- Cluster objects (`zzl-tpuv7-8-job` placeholder Job, node pool, PriorityClass `zzl-tpu-workload`) — `P_JOB`, `NS`, `MAIN_C` in `common.sh`, and the yaml selectors.
