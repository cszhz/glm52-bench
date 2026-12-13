# AgentX c54 3600 s — doc stack, K=3 best config + D TPU_DCP_ONLINE_LSE_COMBINE_WIRE=int8 (2026-12-12)
gen: DOCENV=1 PROFILE=1 WIRE8=1 python3 k8s/gen.py ; proxy PROXY_DECODE_MAX_INFLIGHT=26 ; pd_gate PASSED

| metric | int8 wire (this) | bf16 wire best (1210-1722) |
|---|---|---|
| total tok/s/chip | 30,622.0 | 29,763.6 |
| Mtok/$ @ $1.21 | 91.11 | 88.55 |
| out tok/s | 1781.8 | 1753.3 |
| P90 interactivity | 109.0 | 95.4 |
| TPOT p50/p90/p99 ms | 7.95 / 9.17 / 11.87 | 8.90 / 10.48 / 14.47 |
| TTFT p50 / p90 s | 1.81 / 9.45 | — / 9.06 |
| requests / errors | 6150 / 0 | 6126 / 0 |
