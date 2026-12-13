#!/usr/bin/env python3
# Compare two AgentX runs at the same elapsed time into the profiling phase (requests ended by then).
# Usage: cmp_same_elapsed.py <run_dir_new> <run_dir_base> [elapsed_s; default = new run's current elapsed]
import json, sys
def load(r):
    rows = []
    for l in open(f"{r}/aiperf_artifacts/profile_export.jsonl"):
        d = json.loads(l); md = d["metadata"]; m = d["metrics"]
        if md.get("benchmark_phase") != "profiling": continue
        rows.append((md["request_end_ns"], m.get("time_to_first_token", {}).get("value"),
                     m.get("inter_token_latency", {}).get("value"),
                     (m.get("output_sequence_length", {}).get("value") or 0),
                     (m.get("input_sequence_length", {}).get("value") or 0)))
    rows.sort(); return rows
def start(r):
    for l in open(f"{r}/client.log"):
        if "Phase profiling (profiling) started" in l: return l.split()[0]
def stats(rows, t0, el):
    sel = [x for x in rows if x[0] <= t0 + el * 1e9]
    t = sorted(x[1] for x in sel if x[1] is not None); i = sorted(x[2] for x in sel if x[2] is not None)
    p = lambda a, q: a[min(len(a) - 1, int(len(a) * q))]
    o = sum(x[3] for x in sel); isl = sum(x[4] for x in sel)
    return "P90 TTFT %5.2f s | P90 TPOT %5.2f ms | p50 TPOT %4.2f ms | n=%d | out tok/s %6.0f | in+out tok/s/chip %7.0f" % (
        p(t, .9) / 1000, p(i, .9), p(i, .5), len(sel), o / el, (o + isl) / el / 8)
new, base = load(sys.argv[1]), load(sys.argv[2])
# phase start ~= first profiling credit; use earliest request_end minus small offset via client.log time is local-only,
# so anchor each run at its first profiling request end.
t0n, t0b = new[0][0], base[0][0]
el = float(sys.argv[3]) if len(sys.argv) > 3 else (new[-1][0] - t0n) / 1e9
print("elapsed %.0f s (from first profiling completion)" % el)
print("new : " + stats(new, t0n, el))
print("base: " + stats(base, t0b, el))
