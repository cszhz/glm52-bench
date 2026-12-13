# AgentX c54 3600 s — P and D on campaign_pd_fp4_high_c_opt (bc3c3db5f0) (2026-12-13)
gen: DOCENV=1 PROFILE=1 WIRE8=1 HCO=1 HCO_D=1 python3 k8s/gen.py ; pd_gate PASSED (results/pd_gate_hcod)
D knobs added: TPU_MLA_GATHER_READ_RING=4 TPU_DCP_MLA_MIXED_FUSED_PREP=1 TPU_SC_TOPK_ROW_SCHEDULE=1 (bit-exact)
               TPU_FUSED_OPROJ_AR_WIRE=int8 TPU_MOE_TP_DECODE_AR_WIRE=int8 (lossy, on top of TPU_DCP_ONLINE_LSE_COMBINE_WIRE=int8)

| metric | P+D high_c_opt (this) | P high_c_opt, D eed1342b (1212-1743) | D int8 wire (1212-1207) |
|---|---|---|---|
| total tok/s/chip | 31,922.1 | 31,879.8 | 30,622.0 |
| Mtok/$ @ $1.21 | 94.97 | 94.85 | 91.11 |
| out tok/s | 1886.3 | 1890.4 | 1781.8 |
| P90 interactivity | 103.2 | 99.4 | 109.0 |
| TPOT p50/p90/p99 ms | 8.15 / 9.69 / 13.32 | 8.58 / 10.06 / 12.81 | 7.95 / 9.17 / 11.87 |
| TTFT p50 / p90 s | 1.51 / 8.46 | 1.49 / 8.28 | 1.81 / 9.45 |
| requests / errors | 6706 / 0 | 6660 / 0 | 6150 / 0 |
