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
| `prep_pod.sh` + `prep_common.sh` | prepares the placeholder pods for exec mode (privileged ephemeral container, `/dev/shm` resize, NFS mount at `/zzlfs`, python3.12 and RDMA libs); `deploy_glm.sh` runs it via `PREP` |
| `deploy_glm.sh` + `stop/status/wait/smoke_glm.sh` | **exec mode**: start the server inside two already-running TPU pods via `kubectl exec` |
| `k8s/deploy_glm_k8s.sh`, `k8s/undeploy_glm_k8s.sh`, `k8s/*.yaml` | **Job mode**: a high-priority Job (`priorityclass.yaml`) preempts the DWS placeholder pods on the slice; deleting it hands the nodes back |
| `k8s/run_agentx_k8s.sh` | AgentX benchmark with the official InferenceX client, run inside a bench pod: `bash k8s/run_agentx_k8s.sh <tag> 1,16` (`SVC=` picks the service) |
| `env/` | server configs (vLLM flags + env switches). Children source their parent, then override: `glm52-dp16` → `glm52-ax2` → `glm52-ax2-dcp16` → `glm52-ax2-dcp16-offload` (CPU KV offload, 644 GB) → `-offload-mbt8k` (8K prefill steps); `glm52-ax2-c32-dcp8` is a DCP8 c32 variant |
| `probes/` | diagnostics: `ttft_probe.py` (cached-prefix TTFT vs context length), `hit_probe.py` (prefix-cache hit per request) |

## Before use

Site-specific values are placeholders or defaults you should override:

- `GOOGLE_CLOUD_PROJECT`, `MODEL_URI` (`gs://<bucket>/models/GLM-5.2-FP8`) — required, no default (`env/glm52-dp16.env`).
- `NFS_SERVER_IP` in `k8s/*.yaml` and `NFS_SRC` (`<ip>:/zzlfs`, required by `prep_pod.sh`) — the NFS / Filestore server that provides `/zzlfs` to the pods.
- `/zzlfs/...` paths (`CODE_DIR`, `VENV`, `TOKENIZER_DIR`, `MTK`, `GKE_DIR`) — the scripts must sit on storage the pods also mount.
- Cluster objects (`zzl-tpuv7-8-job` placeholder Job, node pool, PriorityClass `zzl-tpu-workload`) — `P_JOB`, `NS`, `MAIN_C` in `common.sh`, and the yaml selectors.

## Test procedure

### 1. Prerequisites

- A GKE TPU7x 2x2x2 slice (2 nodes). The scripts assume it is held by a DWS placeholder Job (`P_JOB`) whose pods are
  preempted (Job mode) or reused (exec mode).
- Shared storage mounted at `/zzlfs` in every pod: the vllm-torchtpu checkout (`CODE_DIR`), its venv (`VENV`), the
  GLM-5.2 tokenizer / config directory (`TOKENIZER_DIR`) and this directory.
- A CPU bench pod in the same namespace (`BENCH_POD`, default `dsv41-bench`) that mounts `/zzlfs` and has
  `/usr/bin/python3.12`; the client venv `$MTK/bench-venv` and `uv` in `$MTK/bench-bin` live on the shared storage.
- Weights in GCS (`MODEL_URI`), streamed by runai_streamer; set `GOOGLE_CLOUD_PROJECT`.

### 2. Pick a server config

| concurrency | env | layout | max-num-seqs |
|---|---|---|---|
| c1–c16 | `env/glm52-ax2.env` | TP16 × DCP8 + EP16, MTP3 | 16 |
| c32, c48 | `env/glm52-ax2-dcp16.env` | TP16 × DCP16 + flat EP16, MTP3 | 48 |

The concurrency list you benchmark must fit the config's `max-num-seqs`.

### 3. Deploy

Job mode (preempts the placeholder pods; the server runs as the Job's container command):

```bash
bash k8s/deploy_glm_k8s.sh k8s/glm52-ax2.yaml   # env path is the pod_glm.sh argument inside the yaml
```

It raises the placeholder Job's `backoffLimit` (preempted pods count as failures), applies `priorityclass.yaml` and the
yaml, waits for both pods to be Running and host 0 Ready (model load + compile, up to 3 h), then sends a smoke request
through the Service (`glm52-ax2-api`). For c32/c48 change the env argument in the yaml to `env/glm52-ax2-dcp16.env`.

Exec mode (keeps the placeholder pods, starts vLLM inside them):

```bash
bash deploy_glm.sh env/glm52-ax2.env            # prep pods, stop old servers, start both hosts, wait, smoke
bash status_glm.sh                              # processes, /health, log tails
```

### 4. Benchmark: AgentX with the official InferenceX client

```bash
bash k8s/run_agentx_k8s.sh <tag> 1,4,8,16                      # ax2 server
SVC=glm52-ax2-api bash k8s/run_agentx_k8s.sh <tag> 32,48       # ax2-dcp16 server
#   args: <tag> <conc list> [GSM8K questions, default 100; 0 = skip] [duration s, default 3600]
```

The wrapper checks `/v1/models`, then runs `scripts/vllm/benchmark/inferencex/agentx_client.sh` detached in the bench
pod with the published-row settings (`--chips 8 --model-prefix glm5.2 --precision fp8 --spec-method mtp --duration 3600
--fast 0`). The client:

1. clones InferenceX at a pinned ref and installs aiperf and the trace corpus;
2. runs a GSM8K accuracy probe (100 questions, concurrency 8) — a failed probe fails the run;
3. for each concurrency, ascending, on the same live server: replays the AgentX trace corpus with
   `aiperf profile --scenario agentx` (`glm5.2` = uncapped corpus, `--max-context-length 1048576`), 10 warmup requests
   per lane, a 3600 s measurement window, `--failed-request-threshold 0.10`, idle gaps capped at 300 s, a per-point
   cache-bust marker so points do not share KV, server `/metrics` scraped; it waits for the server to drain between
   points.

`FAST=1` is aiperf's fast mode (1200 s window, 1 warmup request per lane, colder caches: 86.8 % vs 95.3 % GPU cache hit
at c16) — quick A/B only, not comparable with the published rows.

### 5. Results

`$MTK/results/agentx-gke-<tag>-<time>/`:

| file | content |
|---|---|
| `client.log` | full client output |
| `summary.md` | GSM8K accuracy (strict-match / flexible-extract) and one row per concurrency: output tok/$, output tok/s total, requests ok, TTFT p50/p90, TPOT p50, P90 interactivity, P90 E2E-normalized interactivity, e2el p50, theoretical cache hit, KV used |
| `<label>_c<N>.json` | the InferenceX result row for concurrency N |
| `conc_<N>/` | aiperf artifacts, `benchmark_command.txt` (the exact aiperf command), workload / metrics plots |
| `gsm8k_c8/` | lm_eval log and samples |

### 6. Tear down

```bash
bash k8s/undeploy_glm_k8s.sh k8s/glm52-ax2.yaml   # Job mode: placeholder pods take the nodes back
bash stop_glm.sh                                  # exec mode: stops vLLM, pods stay
```

### Diagnostics

```bash
python3 probes/ttft_probe.py --url http://glm52-ax2-api:8000 --lengths 16000 64000 128000 256000   # cached-prefix TTFT vs context
python3 probes/hit_probe.py http://glm52-ax2-api:8000                                              # prefix-cache hit per request
```

## Results: AgentX on GLM-5.2-FP8 (2026-12-02)

One TPU7x 2x2x2 slice (8 chips), official InferenceX AgentX client (`agentx_client.sh`), `glm5.2` corpus. Files per run in
[`results/20261202-agentx/`](results/20261202-agentx/): `summary.md` (client table), the InferenceX row json, and
`benchmark_command.txt` (exact aiperf command; server address redacted).

Code: vllm-torchtpu `cszhz/glm52` at `cc92f5f379` (place4k: `f36a0a65c5`, the same tree plus the expert-placement
commits, with `TPU_EXPERT_PLACEMENT=glm52_ep16_c32_4k`). Every server also had `--enable-prompt-tokens-details` and a
torch profiler config except the formal ax2-dcp16 rows.

**Formal** (`--duration 3600 --fast 0`, 10 warmup requests per lane; comparable with the published InferenceX rows):

| run | env | conc | out tok/$ | out tok/s total | requests ok | TTFT p50 / p90 (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|
| `formal-c32-ax2-dcp16` | `glm52-ax2-dcp16` | 32 | 245,957 | 655.9 | 2,550 | 0.596 / 2.793 | 27.8 |
| **`formal-c32-offload644`** | **`glm52-ax2-dcp16-offload`** (644 GB CPU KV) | 32 | **272,538** | **726.8** (+10.8%) | 2,764 | 0.557 / 2.444 | 27.6 |
| `formal-c48-ax2-dcp16` | `glm52-ax2-dcp16` | 48 | 170,916 | 455.8 | 2,090 | 1.127 / 23.72 | 67.7 |

GSM8K (100 questions, concurrency 8) on `formal-c32-ax2-dcp16`: 0.97 strict-match / 0.97 flexible-extract.

**Fast A/B** (`--duration 1200 --fast 1`, 1 warmup request per lane; colder caches, compare only with each other):

| run | change vs `glm52-ax2-dcp16` | out tok/s total | requests ok | TTFT p50 / p90 (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|
| `fast-c32-ax2-dcp16` | none | 493.5 | 850 | 0.658 / 3.619 | 31.7 |
| `fast-c32-place4k` | static expert placement solved for 4K prefill chunks | 455.6 (−7.7%) | 814 | 0.611 / 4.460 | 32.4 |
| `fast-c32-offload644` | 644 GB CPU KV offload | 553.3 (+12.1%) | 951 | 0.660 / 2.743 | 32.9 |
