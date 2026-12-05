#!/usr/bin/env python3
"""Uncached prefill probe: one request with a fresh random prompt of ~N words and max_tokens=1; reports TTFT and
prompt tok/s, optionally wrapping it in /start_profile ... /stop_profile.  Run inside the h0 pod (stdlib only)."""
import argparse, json, random, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="zai-org/GLM-5.2-FP8"); ap.add_argument("--words", type=int, default=30000)
ap.add_argument("--profile", action="store_true"); a = ap.parse_args()
def post(p, b=None):
    return urllib.request.urlopen(urllib.request.Request(a.url + p, data=json.dumps(b or {}).encode(),
                                  headers={"Content-Type": "application/json"}), timeout=1800)
r = random.Random(time.time_ns())
prompt = " ".join(f"w{r.randrange(10**6)}" for _ in range(a.words))
if a.profile: post("/start_profile").read()
t0 = time.time()
d = json.loads(post("/v1/completions", {"model": a.model, "prompt": prompt, "max_tokens": 1, "temperature": 0}).read())
dt = time.time() - t0
if a.profile: post("/stop_profile").read()
n = d["usage"]["prompt_tokens"]; print(f"prompt_tokens={n} TTFT={dt:.3f}s prefill={n / dt:.0f} tok/s")
