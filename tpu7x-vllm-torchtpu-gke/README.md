# GLM-5.2-FP8 on GKE — TPU7x 2x2x2, vllm-torchtpu

Serving and AgentX benchmark scripts for `GLM-5.2-FP8` on one GKE TPU7x 2x2x2 slice
(2 hosts × 4 chips = 8 chips / 16 devices), one vLLM instance across both hosts
(`--nnodes 2`, `TPU_MULTIHOST_BACKEND=mp`).

| | |
|---|---|
| stack | vllm-torchtpu (branch `cszhz/glm52`), vLLM v0.34, torch-tpu 0.3.0, libtpu 0.0.53.2, JAX 0.11.2 |
| layouts | `env/glm52-dp16.env` TP1 × DP16 + EP (nightly) · `env/glm52-ax2.env` TP16 × DCP8 + EP16 + MTP3 (AgentX c1–c16) · `env/glm52-ax2-dcp16.env` TP16 × DCP16 + flat EP16 (AgentX c32/c48, latest) |
| benchmark | official InferenceX AgentX client (`agentx_client.sh`), 3600 s, `--fast 0`, `glm5.2` trace corpus, GSM8K probe |

> **2026-12-03**: the slice moved to placeholder Job `zzl-tpuv7-8b-job` (node pool `zzl-np-tpuv7-8b`, ProvisioningRequest
> `zzl-tpuv7-8b-pr`); `P_JOB` and the yaml node selectors default to it. A step-by-step record of that day's deployment,
> the c32 / c48 / c1–c16 runs and the low-concurrency TPOT regression hunt is in [RUNBOOK-20261203.md](RUNBOOK-20261203.md).
> 2026-12-04 / 05 (VMEM flag, c1–c16 vs InferenceX, c32 replay): [RUNBOOK-20261204.md](RUNBOOK-20261204.md).
> **c1–c16 needs vllm-torchtpu `cszhz/glm52` at `d4afbc8b7e` or later** (see "Low-concurrency fix" below).

## Layout

| path | what |
|---|---|
| `common.sh` | shared variables and kubectl helpers (`host_pod`, `pod_ip`, `kx`); sourced on the dev box. Also puts kubectl on `PATH` and points `KUBECONFIG` at `/tmp/kc-zzl-exec`, generating it with `tools/make_kubeconfig.sh` when missing |
| `tools/make_kubeconfig.sh`, `tools/gcloud_token_cred.sh` | a kubeconfig whose credentials come from an exec plugin that prints a fresh `gcloud auth print-access-token` on every call, for dev boxes without `gke-gcloud-auth-plugin` (a static token expires after 1 h, shorter than a cold start). `CLUSTER=` / `REGION=` override the defaults |
| `tools/xplane_steps.py`, `tools/xplane_gaps.py` | profile analysis: per-module device time, and per-step device busy vs idle with the program that follows each idle gap |
| `pod_glm.sh` | starts `vllm serve` on one host: `INDEX=0\|1 HEAD_IP=<h0 IP> bash pod_glm.sh <env>` |
| `pod_stop.sh` | stops every vLLM process on a host and waits for `/dev/vfio` to free |
| `prep_pod.sh` + `prep_common.sh` | prepares the placeholder pods for exec mode (privileged ephemeral container, `/dev/shm` resize, NFS mount at `/zzlfs`, python3.12 and RDMA libs); `deploy_glm.sh` runs it via `PREP` |
| `deploy_glm.sh` + `stop/status/wait/smoke_glm.sh` | **exec mode**: start the server inside two already-running TPU pods via `kubectl exec`. `VARS="A=1 B=2"` passes extra environment to `pod_glm.sh` (e.g. `CODE_DIR=`, `SERVE_ARGS_MORE=`); the env file is sourced after host 0's IP is known, because the offload env needs `HEAD_IP` |
| `k8s/deploy_glm_k8s.sh`, `k8s/undeploy_glm_k8s.sh`, `k8s/*.yaml` | **Job mode**: a high-priority Job (`priorityclass.yaml`) preempts the DWS placeholder pods on the slice; deleting it hands the nodes back |
| `k8s/run_agentx_k8s.sh` | AgentX benchmark with the official InferenceX client, run inside a bench pod: `bash k8s/run_agentx_k8s.sh <tag> 1,16` (`SVC=` picks the service; `URL=http://<h0 pod IP>:8000` for exec deployments, which have no Service). Returns immediately; the client runs detached |
| `env/` | server configs (vLLM flags + env switches). Children source their parent, then override: `glm52-dp16` → `glm52-ax2` → `glm52-ax2-dcp16` → `glm52-ax2-dcp16-offload` (CPU KV offload, 644 GB) → **`-offload-ref`** (latest c32: aligned to PR #2306's c48 reference config) / `-offload-mbt8k` (8K prefill steps); `glm52-ax2-c32-dcp8` is a DCP8 c32 variant. **`glm52-ax2-novmem`** (c1–c16, latest) drops the global scoped-VMEM flag from `glm52-ax2`; **`-offload-ref-mbs`** (c32, latest) adds `TPU_DCP_MLA_MIXED_BODY_SMALL`; `glm52-ax2-oldstack-1130` is an A/B on the 11-30 stack |
| `probes/` | diagnostics: `ttft_probe.py` (cached-prefix TTFT vs context length), `hit_probe.py` (prefix-cache hit per request), `decode_step_probe.py` (c1 decode: TPOT, step interval, tokens per step, optional mid-decode profile) |

## Before use

Site-specific values are placeholders or defaults you should override:

- `GOOGLE_CLOUD_PROJECT`, `MODEL_URI` (`gs://<bucket>/models/GLM-5.2-FP8`) — required, no default (`env/glm52-dp16.env`).
- `NFS_SERVER_IP` in `k8s/*.yaml` and `NFS_SRC` (`<ip>:/zzlfs`, required by `prep_pod.sh`) — the NFS / Filestore server that provides `/zzlfs` to the pods.
- `/zzlfs/...` paths (`CODE_DIR`, `VENV`, `TOKENIZER_DIR`, `MTK`, `GKE_DIR`) — the scripts must sit on storage the pods also mount.
- Cluster objects (`zzl-tpuv7-8b-job` placeholder Job, node pool, PriorityClass `zzl-tpu-workload`) — `P_JOB`, `NS`, `MAIN_C` in `common.sh`, and the yaml selectors.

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

Code: vllm-torchtpu `cszhz/glm52` at `cc92f5f379`. The offload run's server also had `--enable-prompt-tokens-details`
and a torch profiler config.

`--duration 3600 --fast 0`, 10 warmup requests per lane (comparable with the published InferenceX rows):

| run | env | conc | out tok/$ | out tok/s total | requests ok | TTFT p50 / p90 (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|
| `formal-c32-ax2-dcp16` | `glm52-ax2-dcp16` | 32 | 245,957 | 655.9 | 2,550 | 0.596 / 2.793 | 27.8 |
| **`formal-c32-offload644`** | **`glm52-ax2-dcp16-offload`** (644 GB CPU KV) | 32 | **272,538** | **726.8** (+10.8%) | 2,764 | 0.557 / 2.444 | 27.6 |
| `formal-c48-ax2-dcp16` | `glm52-ax2-dcp16` | 48 | 170,916 | 455.8 | 2,090 | 1.127 / 23.72 | 67.7 |

GSM8K (100 questions, concurrency 8) on `formal-c32-ax2-dcp16`: 0.97 strict-match / 0.97 flexible-extract.

## Results: AgentX on GKE (2026-12-03)

Same slice type on GKE (placeholder Job `zzl-tpuv7-8b-job`, exec mode), same client settings (`--duration 3600 --fast 0`).
Files in [`results/20261203-agentx-gke/`](results/20261203-agentx-gke/).

| run | env | code | conc | out tok/$ | out tok/s total | requests ok | TTFT p50 / p90 (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| `c32-offload644` | `glm52-ax2-dcp16-offload` | `cc92f5f379` | 32 | 274,246 | 731.3 | 2,779 | 0.560 / 2.675 | 27.3 |
| `c48-offload644` | `glm52-ax2-dcp16-offload` | `cc92f5f379` | 48 | 249,360 | 665.0 | 2,824 | 0.838 / 5.072 | 49.1 |

- c32 matches the 12-02 VM run of the same config (`formal-c32-offload644`: 726.8 tok/s, TPOT 27.6 ms) within one-run noise.
- c48 with CPU KV offload vs `formal-c48-ax2-dcp16` without it: +45.9 % tok/s, TTFT p90 23.7 → 5.1 s, TPOT 67.7 → 49.1 ms
  (different code dates, one run each).
- `c1-c16-ax2-before-fix` (`glm52-ax2.env` + `TPU_DECODE_BEFORE_PREFILL=1`, code `f36a0a65c5`; GSM8K 1.00 / 1.00) ran
  **before** the fix below; its TPOT is about 2x the 11-30 VM ladder on the older stack and should not be used.

### Low-concurrency fix (vllm-torchtpu `d4afbc8b7e`)

With torch-tpu 0.3.0, `arm_norm_qkva` (`TPU_FUSED_NORM_QKVA=1`, set only in `glm52-ax2.env`) built its four `[1, n]` rows
with `reshape(1, -1).clone()`, which torch-tpu satisfies by aliasing the 1-D buffer. Every layer then re-materialized
them as an eager `tt_jit_execute_as_strided` program on every step: 76 extra programs and 6.6 ms of device idle per
17.2 ms decode step at c1. Building the rows with `fresh_buffer` removes them:

| c1 decode (`probes/decode_step_probe.py`, 2000 tokens) | before | after |
|---|---:|---:|
| TPOT | 7.45 ms | 2.63 ms |
| step interval p50 | 16.8 ms | 9.3 ms |
| device idle per step (trace) | 6.6 ms (38 %) | 0.2 ms (2 %) |
| programs per step | 104 | 28 |

The c32 / c48 configs unset the #2681 switches (including `TPU_FUSED_NORM_QKVA`) and were not affected.


### 2026-12-04: c32 aligned to PR #2306's reference config

[`env/glm52-ax2-dcp16-offload-ref.env`](env/glm52-ax2-dcp16-offload-ref.env) = `glm52-ax2-dcp16-offload` with the launch
settings of vllm-torchtpu PR #2306 ("c48 reference serving config"): `TPU_SPARSE_MLA_PACKED_ROPE=1`,
`TPU_DCP_MLA_UV_BEFORE_MERGE=1`, `TPU_MLA_SPARSE_SPLIT_Q=1`, `TPU_STREAMIDX_SMALL_BUCKET_TOKENS=256`,
`--max-num-seqs` 32, KV cache 30e9, CPU KV offload 600 GB. Code: `cszhz/glm52` at `f36a0a65c5`.
Files in [`results/20261204-agentx/`](results/20261204-agentx/).

| run | out tok/$ | out tok/s total | requests ok | TTFT p50 / p90 (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|
| `formal-c32-offload644` (12-02) | 272,538 | 726.8 | 2,764 | 0.557 / 2.444 | 27.6 |
| **`formal-c32-offload-ref`** (12-04) | **301,281** | **803.4** (+10.5%) | 3,003 | 0.490 / 2.630 | 23.0 |

InferenceX's tpuv7 c32 row (2026-11-02) is 856.5 output tok/s. The trial-7 code ports tried on top (moe_tp_decode
128-row bucket, `TPU_STREAMIDX_MIXED_DECODE_SPLIT`) and `TPU_DCP_MLA_MIXED_BODY_SMALL` + `TPU_DECODE_BEFORE_PREFILL`
stayed within 802–806. c48 with this config (`--max-num-seqs` 48, KV 36e9) hit a SparseCore fatal error during
precompile and has no result yet.

## Results: AgentX on GKE vs InferenceX (2026-12-05)

Reference: InferenceX's tpuv7 / vllm / fp8 GLM-5.2 rows (2026-11-02, 3600 s, 8 chips, TP16 / DCP8 for c1–c16,
TP16 / EP16 for c32), from `https://inferencex.semianalysis.com/api/v1/benchmarks?model=GLM-5.2` — the latest
tpuv7 date on the site as of 2026-12-05. Same client settings as above (`--duration 3600 --fast 0`), same dataset
(`semianalysis_cc_traces_weka_062126`); request mix matches (c16: mean input 134,066 vs 136,094 tokens, mean output
964 vs 963, theoretical cache hit 0.972 vs 0.972). Files in [`results/20261205-agentx-gke/`](results/20261205-agentx-gke/).
How the c1–c16 config was found: [RUNBOOK-20261204.md](RUNBOOK-20261204.md).

### c1–c16: `glm52-ax2-novmem` (code `d4afbc8b7e`)

[`env/glm52-ax2-novmem.env`](env/glm52-ax2-novmem.env) = `glm52-ax2.env` without the global
`--xla_tpu_scoped_vmem_limit_kib=57344`, plus `VARS="TPU_DECODE_BEFORE_PREFILL=1"`. GSM8K 100: 0.99 / 0.99.

| conc | out tok/s InferenceX / ours | TPOT p50 (ms) InferenceX / ours | TTFT p90 (s) InferenceX / ours | P90 intvty InferenceX / ours |
|---:|---|---|---|---|
| 1 | 150.4 / **154.9** (+3.0%) | 2.86 / 2.90 | 1.206 / **1.000** | 308.6 / 260.2 |
| 4 | 222.0 / **232.5** (+4.7%) | 2.97 / 3.37 | 1.227 / **0.922** | 213.7 / 212.9 |
| 8 | 403.4 / **418.1** (+3.6%) | 4.33 / **4.22** | 1.182 / **0.931** | 125.9 / **133.5** |
| 12 | 484.0 / **496.8** (+2.6%) | 5.56 / **5.13** | 1.658 / **1.171** | 94.7 / **99.0** |
| 16 | 595.0 / 588.1 (-1.2%) | 7.72 / 8.07 | 2.111 / **1.684** | 60.4 / 47.2 |

### c32: the best VM config replayed on GKE

[`env/glm52-ax2-dcp16-offload-ref-mbs.env`](env/glm52-ax2-dcp16-offload-ref-mbs.env) = `glm52-ax2-dcp16-offload-ref`
+ `TPU_DCP_MLA_MIXED_BODY_SMALL` (re-exported last: `glm52-ax2-dcp16.env` unsets it, so a `VARS=` prefix does not
survive) + `VARS="TPU_DECODE_BEFORE_PREFILL=1"`. Code: local vllm-torchtpu commit `6c1ae390d2` (`f36a0a65c5` + the
moe_tp_decode 128-row bucket and `TPU_STREAMIDX_MIXED_DECODE_SPLIT`; not on a public branch). Effective env and
launch args were checked line by line against the VM run's log.

| c32 | out tok/s | TTFT p90 (s) | TPOT p50 (ms) | P90 intvty |
|---|---:|---:|---:|---:|
| InferenceX tpuv7 (11-02) | 856.5 | 3.471 | 17.64 | 32.4 |
| VM, same config (12-04) | 805.7 | 2.394 | 23.07 | 23.5 |
| **GKE (12-05)** | **803.5** | **2.354** | **22.94** | **23.3** |
