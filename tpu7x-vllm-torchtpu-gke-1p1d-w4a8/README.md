# GLM-5.2 FP4 (W4A8) 1P1D on GKE — 8 TPU7x chips, vllm-torchtpu

Reproduction and tuning of the MediaTek "Ninja" workdoc recipe (FP4 W4A8 1P1D, AgentX c54) on `zzl-np-tpuv7-8`:
one prefill (P) and one decode (D) engine, each a standalone 2x2x1 (one host, 4 chips) — 8 chips total.

| | |
|---|---|
| code | vllm-torchtpu branch [`cszhz/glm52-1p1d-w4a8`](https://github.com/vllm-project/vllm-torchtpu/tree/cszhz/glm52-1p1d-w4a8) at `bc3c3db5f0` (= `campaign_pd_fp4_high_c_opt`: the workdoc's `eed1342b` + 27 commits), unmodified; P and D both run it |
| stack | workdoc image versions: torch 2.13.0+cpu, torch-tpu 0.1.1 (built from source, sha256 `65acf309…`), libtpu 0.0.47, vLLM v0.29.0 — [`env/build_venv_doc.sh`](env/build_venv_doc.sh), [`docker/Dockerfile`](docker/Dockerfile) |
| weights | `gs://zzl-bucket/models/GLM-5.3` streamed with runai_streamer (served as `zai-org/GLM-5.2-FP8`); routed experts requantized to FP4 (block 512) at load |
| P | TP8 × DCP8 (interleave 4), EP8, MTP 1, MBT 4096, PrefixAwareScheduler, Raiden lazy CPU tier 550 GiB |
| D | TP8 × DCP8, EP8, MTP 3 (synthetic AL 2.99), max-num-seqs 24, MBT 256, KvPrefetchAsyncScheduler, NVFP4 decode MoE |
| proxy | workdoc proxy, prefix_hash, `PROXY_DECODE_MAX_INFLIGHT=26`, admit after prefill |
| extra | `--xla_tpu_dvfs_p_state=7` on both legs |
| benchmark | aiperf (agentx-harness 1.0.14) `inferencex-agentx-mvp`, `semianalysis_cc_traces_weka_062126`, c54, 3600 s, 10 warmup requests per lane — [`client/run_agentx.sh`](client/run_agentx.sh) |

[`k8s/gen.py`](k8s/gen.py) turns the workdoc `shared_folder` manifests into ours (single-host TPU env, node pinning,
gs:// weights, priority class, persisted compile caches, the experiment switches below);
[`k8s/glm-pd-w4a8-doc.yaml`](k8s/glm-pd-w4a8-doc.yaml) is the manifest of the best run
(`DOCENV=1 PROFILE=1 WIRE8=1 HCO=1 HCO_D=1 python3 gen.py`).

## Results (AgentX c54 / 3600 s, 8 chips, $1.21 per chip-hour)

| run | total tok/s/chip | Mtok/$ (in+out) | out tok/s | out tok/$ | TPOT p50 / p90 / p99 | P90 interactivity | P90 TTFT | requests |
|---|---|---|---|---|---|---|---|---|
| [P + D high_c_opt, D int8 wires](results/c54-3600-pd-high-c-opt-int8-wires) | **31,922** | **94.97** | 1886 | 701,554 | 8.15 / 9.69 / 13.32 ms | 103.2 | 8.46 s | **6706** |
| [P high_c_opt + D int8 wire](results/c54-3600-p-high-c-opt-int8-wire) | 31,880 | 94.85 | **1890** | **703,041** | 8.58 / 10.06 / 12.81 ms | 99.4 | **8.28 s** | 6660 |
| [D int8 wire](results/c54-3600-int8-wire) | 30,622 | 91.11 | 1782 | 662,653 | 7.95 / **9.17** / 11.87 ms | **109.0** | 9.45 s | 6150 |
| [workdoc config (bf16 wire)](results/c54-3600-bf16-wire) | 29,764 | 88.55 | 1753 | 652,054 | 8.90 / 10.48 / 14.47 ms | 95.4 | 9.06 s | 6126 |
| [newer stack (torch-tpu 0.3.0, libtpu 0.0.53.2)](results/c54-3600-newer-stack-tt030) | 25,953 | 77.22 | 1485 | 552,077 | 11.93 / 16.03 / 24.40 ms | 62.4 | 15.15 s | 5241 |
| workdoc reference (12-08) | 28,399 | 84.49 | ~1500 | — | 9.61 / 11.81 / — ms | 84.6 | 13.28 s | 5606 |

All runs: 0 errors except the newer-stack run (1). Each run passed the workdoc `pd_gate.py` check (`results/*/pd_gate.log`)
before the benchmark.

## What mattered

- **Workdoc software stack.** The same code on torch-tpu 0.3.0 / libtpu 0.0.53.2 needed three workarounds (float8
  `fresh_buffer` cherry-pick, XLA deannotate flag, prefill streamidx chunk 4096) and was 13% slower; the doc stack
  (torch-tpu 0.1.1 built from source, libtpu 0.0.47) needs no patches.
- **P host memory.** With 590 GiB of CPU tier P was OOM-killed at the 900 Gi limit during warmup; 550 GiB fits.
- **D int8 DCP combine wire** (`TPU_DCP_ONLINE_LSE_COMBINE_WIRE=int8`, `WIRE8=1`): the decode DCP online-LSE combine
  (~3 ms of a ~25 ms step, 12%) sends int8 + one f32 scale per (token, head) row instead of bf16. P90 TPOT
  10.48 → 9.17 ms with +2.9% throughput. Lossy; gated on pd_gate only (no downstream eval).
- **P on high_c_opt** (`HCO=1`, P only; D unchanged): paced host-tier loads (`TPU_OFFLOAD_LOAD_INFLIGHT_BLOCKS=32`),
  indexer exchange split (`TPU_DCP_INDEXER_A2A_SPLIT=2`), absorb under the indexer (`TPU_PREFILL_QB_ABSORB_UNDER_INDEXER=merge`),
  sparse-MLA levers (`TPU_DCP_MLA_MIXED_BATCH=32`, `TPU_PREFILL_GATHER_LIVE_WRITES=1`, window cache 8192 rows),
  `TPU_SC_TOPK_ROW_SCHEDULE=1`. +4.1% Mtok/$, +8.3% requests, P90 TTFT −1.2 s; P90 TPOT rose 9.17 → 10.06 ms because
  more requests reach D at once.
- **D on high_c_opt** (`HCO_D=1`, P unchanged): bit-exact decode levers `TPU_MLA_GATHER_READ_RING=4`,
  `TPU_DCP_MLA_MIXED_FUSED_PREP=1`, `TPU_SC_TOPK_ROW_SCHEDULE=1`, plus lossy int8 inter-chip stages for the o_proj
  all-reduce (`TPU_FUSED_OPROJ_AR_WIRE=int8`) and the MoE reduce-scatter (`TPU_MOE_TP_DECODE_AR_WIRE=int8`).
  P90 TPOT 10.06 → 9.69 ms, p50 8.58 → 8.15 ms, throughput unchanged (+0.1%), P90 TTFT +0.2 s. Three int8 wires on D
  now; pd_gate passes with larger logprob deltas (7K needle via proxy 0.74 → 0.99), no downstream eval.
- **Did not help:** decode MTP 4 (AL 3.33): P90 TPOT 14.2 ms, ~1390 out tok/s (aborted). Capping D admission at 14
  lowers TPOT but costs throughput (rejected).
- **Startup.** Compile caches (VLLM_CACHE_ROOT, TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR) run on
  pod-local disk, restored from / saved to a tar on NFS: P 53 → 18 min, D 78 → 52 min (of which ~30 min is untarring
  the ~180 GB D cache). The D cache grows with every variant (286 GB after int8, ~395 GB with high_c_opt) and its
  restore alone then takes 50+ min, longer than a cold compile; it needs slimming (tier3 + vllm only).

## Decode step (best config, profile)

~25 ms per step at 80 tokens (20 seqs × 4): FP4 MoE ≈ 12 ms (at the HBM roofline), DCP combine 3.0 ms (bf16; int8
halves the bytes), indexer ~3.4 ms, sparse MLA + gather ~2.2 ms, o_proj all-reduce 1.5 ms. P90 TPOT ≈ 1.18 × step / 2.99.

## Files

- `k8s/` — manifest generator and the best run's manifest
- `env/` — venv builders (doc stack / newer stack), pinned constraints, pip freezes, the gs:// config pull-lock patch
- `docker/Dockerfile` — the doc stack as an image (not built here; pods extract the venv tar from NFS)
- `client/` — AgentX client, live report, same-elapsed run comparison, the experiment chains (ready → pd_gate → c54 3600 s)
- `tools/` — xplane profile analysis
- `results/` — summary, aiperf JSON/CSV/console and pd_gate log per run
