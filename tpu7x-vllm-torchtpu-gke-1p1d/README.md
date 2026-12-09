# GLM-5.2-FP8 1P1D on GKE — two TPU7x 2x2x2 slices, vllm-torchtpu

Prefill/decode disaggregation for `GLM-5.2-FP8` under the official InferenceX AgentX client: one prefill (P) and one
decode (D) engine, each on its own TPU7x 2x2x2 slice (2 hosts × 4 chips = 8 chips / 16 devices), KV moved by Raiden
Stage-3 (TPURaidenConnector, GLM DCP identity: P rank k ships its pages to D rank k).

| | |
|---|---|
| code | vllm-torchtpu branch [`cszhz/glm52-1p1d`](https://github.com/vllm-project/vllm-torchtpu/tree/cszhz/glm52-1p1d) at `a5205f4d76`; vLLM v0.34, torch-tpu 0.3.0, libtpu 0.0.53.2 |
| P | TP16 × DCP16 (interleave 4), flat EP16, MTP 3, MBT 4096, FCFS + short-prompt-first (2048 tokens, 30 s starvation guard), Raiden CPU offload 800 GiB, `--xla_tpu_dvfs_p_state=7` — [`config/p.env`](config/p.env) |
| D | TP16 × DCP16, flat EP16 (kernel_rg), MTP 3 with the InferenceX golden acceptance length 2.99 (synthetic), suffix-only Stage-3 loads, 256-token local prefix hits (`TPU_RAIDEN_CONSUMER_FINE_PREFIX`), Raiden CPU offload 600 GiB, `--xla_tpu_dvfs_p_state=7` — [`config/d.env`](config/d.env) |
| proxy | `examples/disagg/toy_proxy_server.py` on P host 0, `:8000 → P :8100 → D :8200`; append-only cached turns (≤ 4096 new tokens, prompt end finished on D ≤ 15 s ago) go straight to D — [`config/proxy.sh`](config/proxy.sh) |
| benchmark | InferenceX AgentX (`agentx_client.sh`, full warmup: 10 requests per lane), `semianalysis_cc_traces_weka_062126` |

`config/*.env` are the effective env and serve args exported from the serving runs (placeholders for IPs / model URI)
and are the reference. `env/`, `deploy_*.sh`, `pod_glm.sh`, `k8s/` are the scripts that produced them on our cluster
(NFS paths under `/zzlfs/mtk`); `tools/run_pd_c60_c48.sh` is the restart + c60 / c48 chain used on 12-09.

## Results (AgentX, 1P1D = 2 slices; out tok/$ counts both)

| run | conc / window | out tok/s | out tok/$ | P90 TPOT | P90 interactivity | P90 TTFT | p50 TTFT |
|---|---|---|---|---|---|---|---|
| [12-09 dvfs 7 + direct-to-D](results/20261209-agentx-gke-1p1d/c48-3600-dvfs-directd) | c48 / 3600 s | **1321** | **495,469** | 19.5 ms | 51.2 | 14.8 s | 0.59 s |
| [12-08 P 900 GiB, all turns via P](results/20261208-agentx-gke-1p1d/c48-3600-off900-nodirect) | c48 / 3600 s | 1294 | 485,333 | 14.4 ms | 69.7 | 19.8 s | 6.3 s |
| [12-09 dvfs 7, all turns via P](results/20261209-agentx-gke-1p1d/c48-3600-dvfs-nodirect) | c48 / 3600 s | 1284 | 481,450 | 14.3 ms | 69.7 | 27.4 s | 3.0 s |
| [12-09 dvfs 7 + direct-to-D](results/20261209-agentx-gke-1p1d/c60-3600-dvfs-directd) | c60 / 3600 s | 1285 | 481,812 | 19.2 ms | 52.1 | 72.7 s | 1.22 s |
| [direct-to-D, append-only](results/20261209-agentx-gke-1p1d/c60-900-directd-append) | c60 / 900 s | 1096 | 411,162 | 20.2 ms | 49.5 | 73.5 s | 0.51 s |
| [all turns via P](results/20261209-agentx-gke-1p1d/c60-900-off900-sf-nodirect) | c60 / 900 s | 682 | 255,886 | 11.2 ms | 89.6 | 128.5 s | 13.5 s |
| [direct-to-D, block-aligned D hits (v1)](results/20261209-agentx-gke-1p1d/c60-900-directd-v1-blockaligned) | c60 / 900 s | 540 | 202,657 | 66 ms | 15.1 | 77.8 s | 20.3 s |
| [P 550 GiB, all turns via P](results/20261208-agentx-gke-1p1d/c32-900-off550-nodirect) | c32 / 900 s | 1004 | 376,661 | 14.2 ms | 70.5 | 13.3 s | 2.8 s |

Reference: single-slice mixed serving (round 4, TP16 × DCP16) c32 900 s: 712.5 out tok/s, ~270K out tok/$, P90 TPOT 49 ms.

## What mattered

- **P host memory → CPU prefix cache.** The P/D connector's bounded staging (8 leases × one 1M-context request per
  shard, 25 GB per worker) and a 16 GiB premapped buffer left little room for offload; 2 leases + 8 GiB freed ~220 GB
  per host. Offload size is the total over both hosts. 900 GiB fit before the dvfs recompile, 800 GiB after it.
  Compile caches must run from local disk (`/tmp`; NFS-backed caches cost ~140 GB per host), and the torch_tpu tier-2
  cache lives in `/dev/shm` (RAM), so it is off on P. c48 went 527 → 981 tok/s from 550 to 900 GiB.
- **Golden acceptance length.** Real MTP acceptance at temperature 1.0 / top_p 0.95 was 2.23 (MTP 3); InferenceX
  AgentX submissions use the committed golden AL (`infx/golden_al_distribution/glm5.2_mtp.yaml`, 2.99 for MTP 3).
  MTP 5 with real acceptance was slower (longer verify steps).
- **Direct-to-D.** D has TPOT headroom while P queues. D's local prefix hits used to be whole 16384-token blocks
  (block_size × DCP16) minus one more block for MTP; `TPU_RAIDEN_CONSUMER_FINE_PREFIX` gives D 256-token hits while
  P/D loads stay block-aligned. The decode engine registers a sub-block entry only at a prompt's end, so the proxy
  sends a turn to D only when it extends an earlier prompt that finished on D ≤ 15 s ago. With that, D recomputed a
  median ~1.7K tokens per direct turn and none over 8K.
- **Remaining gap.** P90 TTFT at c60 (~73 s) is P-bound: new sessions and large appended turns still prefill on one
  TP16 P (~11–12K tok/s). At c48 direct-to-D trades TPOT for TTFT: same P/D (dvfs 7, P 800 GiB), all turns via P gave 1284 tok/s, P90 TPOT 14.3 ms, P90 TTFT 27.4 s; direct-to-D gave 1321 tok/s, P90 TPOT 19.5 ms, P90 TTFT 14.8 s.

## Tried and not used

- DP16 attention + EP16 on both P and D (with llm-d prefix routing): 577 tok/s, P90 TPOT 25 ms at c60 900 s — a DP16 D
  step does not shrink at small batch (EP lockstep), so TPOT stayed ~19 ms p50.
- Pipeline-parallel P: GLM's Raiden admission rejects PCP and PP does not support speculative decoding (D needs the MTP
  layer's prompt KV).
- Direct-to-D with a capacity-only residency model: either too optimistic (evicted / diverged prefixes recomputed
  16–32K tokens on D) or an LRU cliff (nothing matched).
