# AgentX c54 3600 s — P on campaign_pd_fp4_high_c_opt (bc3c3db5f0), D = eed1342b + int8 combine wire (2026-12-12)
gen: DOCENV=1 PROFILE=1 WIRE8=1 HCO=1 python3 k8s/gen.py ; pd_gate PASSED (results/pd_gate_hco)
P knobs: TPU_OFFLOAD_LOAD_INFLIGHT_BLOCKS=32 TPU_DCP_INDEXER_A2A_SPLIT=2 TPU_PREFILL_QB_ABSORB_UNDER_INDEXER=merge
         TPU_DCP_MLA_MIXED_BATCH=32 TPU_PREFILL_GATHER_LIVE_WRITES=1 TPU_SC_TOPK_ROW_SCHEDULE=1

| metric | P high_c_opt (this) | int8 wire (1212-1207) | bf16 best (1210-1722) |
|---|---|---|---|
| total tok/s/chip | 31,879.8 | 30,622.0 | 29,763.6 |
| Mtok/$ @ $1.21 | 94.85 | 91.11 | 88.55 |
| out tok/s | 1890.4 | 1781.8 | 1753.3 |
| P90 interactivity | 99.4 | 109.0 | 95.4 |
| TPOT p50/p90/p99 ms | 8.58 / 10.06 / 12.81 | 7.95 / 9.17 / 11.87 | 8.90 / 10.48 / 14.47 |
| TTFT p50 / p90 s | 1.49 / 8.28 | 1.81 / 9.45 | — / 9.06 |
| requests / errors | 6660 / 0 | 6150 / 0 | 6126 / 0 |
