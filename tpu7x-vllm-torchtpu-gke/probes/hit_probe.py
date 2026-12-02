#!/usr/bin/env python3
"""Per-request prefix-cache hit (from vllm:prefix_cache_* counter deltas) for a cached long prompt + a small suffix."""
import json, random, re, sys, time, urllib.request
URL = sys.argv[1] if len(sys.argv) > 1 else "http://glm52-agentx-api:8000"
W = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
def text(n, seed):
    r = random.Random(seed); return " ".join(f"{r.choice(W)}{r.randint(0,999)}" for _ in range(n))
def metrics():
    d = {}
    for l in urllib.request.urlopen(URL + "/metrics", timeout=30).read().decode().splitlines():
        m = re.match(r'(vllm:prefix_cache_(?:queries|hits)_total)\{[^}]*\}\s+([0-9.eE+]+)', l)
        if m: d[m.group(1)] = d.get(m.group(1), 0) + float(m.group(2))
    return d
def post(prompt):
    body = json.dumps({"model": "zai-org/GLM-5.2-FP8", "prompt": prompt, "max_tokens": 1, "temperature": 0}).encode()
    t = time.perf_counter()
    out = json.loads(urllib.request.urlopen(urllib.request.Request(URL + "/v1/completions", data=body, headers={"Content-Type": "application/json"}), timeout=1800).read())
    return time.perf_counter() - t, out["usage"]["prompt_tokens"]
print(f"{'ctx':>8} {'prompt':>8} {'hit':>8} {'recomputed':>10} {'latency s':>9}")
for i, L in enumerate([int(x) for x in sys.argv[2:]] or [27000, 109000, 219000]):
    prefix = text(L // 2, 7000 + i); post(prefix)
    for k in range(2):
        a = metrics(); dt, n = post(prefix + " " + text(25, 90000 + 10 * i + k)); time.sleep(1); b = metrics()
        q = b["vllm:prefix_cache_queries_total"] - a["vllm:prefix_cache_queries_total"]
        h = b["vllm:prefix_cache_hits_total"] - a["vllm:prefix_cache_hits_total"]
        print(f"{L:>8} {n:>8} {h:>8.0f} {n - h:>10.0f} {dt:9.2f}   (queries counted {q:.0f})", flush=True)
