# w4a8 FP4 W4A8 1P1D, AgentX c54 3600 s (2026-12-10, zzl-tpu-gke zzl-np-tpuv7-8, 8 tpu7x chips)

| metric | this run | workdoc (amanseervi, 12-08) |
|---|---|---|
| total tok/s/chip | 25,953.4 | 28,398.5 |
| Mtok/$ at $1.21/chip-hr (in+out) | 77.22 | 84.49 |
| out tok/s (8 chips) | 1484.5 | ~1500 (est.) |
| out tok/$ at $1.21/chip-hr | 552,077 | - |
| P90 interactivity | 62.4 | 84.6 |
| P90 TTFT | 15.15 s | 13.28 s |
| TPOT p50 / p90 / p99 | 11.93 / 16.03 / 24.40 ms | 9.61 / 11.81 / - ms |
| TTFT p50 / p99 | 3.23 / 123.7 s | - |
| requests (errors) | 5241 (1) | 5606 (3) |
| duration | 3630 s | 3630 s |

Setup: see /zzlfs/mtk/w4a8/k8s/gen.py (workdoc manifests + changes) and env/build_venv.sh.
Deviations from the workdoc: torch-tpu 0.3.0 + libtpu 0.0.53.2 (workdoc 0.1.1 + 0.0.47); vllm-torchtpu eed1342b + 9cf73c73e3
(float8 fresh_buffer); weights GLM-5.3 streamed from gs:// (runai_streamer, served as zai-org/GLM-5.2-FP8);
--xla_tpu_dvfs_p_state=7 and --xla_tpu_scheduling_annotation_deannotate_unsupported_groups=true; prefill
TPU_STREAMIDX_CHUNK_TOKENS=4096 (workdoc 256); decode compile cache on disk; client = agentx-harness 1.0.14 on the dev box.
