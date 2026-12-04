#!/usr/bin/env python3
"""c1 decode probe: one streaming request with a long forced output; reports TPOT, the interval between streamed
chunks (= one target step with MTP), tokens per chunk, and optionally captures a short profiler trace mid-decode
(server must be started with --profiler-config).  Run inside the h0 pod (stdlib only):
  python3 decode_step_probe.py [--url http://localhost:8000] [--max-tokens 1500] [--profile-at 8 --profile-secs 3]"""
import argparse, json, statistics, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000"); ap.add_argument("--model", default="zai-org/GLM-5.2-FP8")
ap.add_argument("--max-tokens", type=int, default=1500); ap.add_argument("--prompt-words", type=int, default=2000)
ap.add_argument("--profile-at", type=float, default=0); ap.add_argument("--profile-secs", type=float, default=3)
a = ap.parse_args()
def post(path, body=None):
    r = urllib.request.Request(a.url + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=600)
prompt = "Summarize the following notes in great detail, section by section.\n" + " ".join(f"note{i % 97} value {i}" for i in range(a.prompt_words))
body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens, "temperature": 0,
        "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
if a.profile_at:
    def prof():
        time.sleep(a.profile_at); post("/start_profile").read(); print(f"[profile] start at +{a.profile_at}s", flush=True)
        time.sleep(a.profile_secs); post("/stop_profile").read(); print(f"[profile] stop after {a.profile_secs}s", flush=True)
    threading.Thread(target=prof, daemon=True).start()
t0 = time.time(); times = []; ntok = []; usage = None
with post("/v1/chat/completions", body) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        d = json.loads(line[5:])
        if d.get("usage"): usage = d["usage"]
        if d.get("choices"):
            delta = d["choices"][0].get("delta", {}); txt = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
            if txt: times.append(time.time())
t_end = time.time(); out = usage["completion_tokens"] if usage else len(times)
gaps = [b - a_ for a_, b in zip(times, times[1:])]
ttft = times[0] - t0
print(f"prompt_tokens={usage and usage['prompt_tokens']} completion_tokens={out} TTFT={ttft:.3f}s")
print(f"TPOT (decode time / (tokens-1)) = {1000 * (t_end - times[0]) / max(out - 1, 1):.2f} ms")
print(f"chunks={len(times)} tokens/chunk={out / max(len(times), 1):.2f}  chunk interval p50={1000 * statistics.median(gaps):.2f} ms "
      f"p10={1000 * sorted(gaps)[len(gaps) // 10]:.2f} p90={1000 * sorted(gaps)[9 * len(gaps) // 10]:.2f}")
