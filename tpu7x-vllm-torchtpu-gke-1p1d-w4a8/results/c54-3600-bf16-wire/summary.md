# w4a8 FP4 W4A8 1P1D, workdoc software stack, AgentX c54 3600 s (2026-12-10 17:22, zzl-np-tpuv7-8, 8 tpu7x chips)

| metric | this run (workdoc stack) | workdoc (amanseervi 12-08) | CDK j-83aa632f | newer stack run (12-10 05:09) |
|---|---|---|---|---|
| total tok/s/chip | **29,763.6** | 28,398.5 | 29,149.8 | 25,953.4 |
| Mtok/$ at $1.21/chip-hr (in+out) | **88.55** | 84.49 | 86.73 | 77.22 |
| out tok/s (8 chips) | 1753.3 | - | - | 1484.5 |
| out tok/$ at $1.21/chip-hr | 652,072 | - | - | 552,077 |
| P90 interactivity | **95.4** | 84.6 | 84.1 | 62.4 |
| P90 TTFT | **9.06 s** | 13.28 s | 11.72 s | 15.15 s |
| TPOT p50 / p90 / p99 | 8.90 / 10.48 / 14.47 ms | 9.61 / 11.81 / - ms | - | 11.93 / 16.03 / 24.40 ms |
| TTFT p50 / p99 | 1.83 / 101.8 s | - | - | 3.23 / 123.7 s |
| requests (errors) | 6126 (0) | 5606 (3) | - | 5241 (1) |

Stack: torch-tpu 0.1.1+release.2026.9.22.20261003154636 (built from public source per the workdoc, sha256 65acf309... matches),
libtpu 0.0.47, tpu-sync-torch 0.0.1.dev20261012084241, jax 0.11.2, vLLM v0.29.0, vllm-torchtpu eed1342b (no patches);
env ConfigMaps = workdoc. Deviations: weights GLM-5.3 streamed from gs:// (runai_streamer, served as zai-org/GLM-5.2-FP8,
+ API-server pull-lock patch in vLLM); --xla_tpu_dvfs_p_state=7; prefill CPU tier 550 GiB (workdoc 590; P OOM-killed
at the 900 Gi limit with 590); decode compile cache on disk; client agentx-harness 1.0.14 on the dev box.
Manifests: /zzlfs/mtk/w4a8/k8s/glm-pd-w4a8-doc.yaml (DOCENV=1 python3 gen.py). Venv: env/build_venv_doc.sh.
Earlier attempt (14:47) on the same stack stopped at 35 min: decode SparseCore UserFatal (device-side), see logs/decode-1210-0825.log.
