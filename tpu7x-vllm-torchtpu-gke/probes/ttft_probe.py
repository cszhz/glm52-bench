#!/usr/bin/env python3
"""TTFT of a cached-prefix request vs context length.

For each context length L: send a prompt of ~L tokens once (warms the prefix cache), then the same prompt plus ~N
new tokens (streaming, max_tokens=1) a few times with different suffixes, and report the TTFT. With the prefix
cached, only the suffix needs prefill, so TTFT should be roughly flat in L; growth with L points at a per-request
cost proportional to the context.

  python3 ttft_probe.py --url http://glm52-agentx-api:8000 --lengths 16000 64000 128000 256000
"""
import argparse
import json
import random
import time
import urllib.request

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec "
         "romeo sierra tango uniform victor whiskey xray yankee zulu").split()


def text(n_words, seed):
    r = random.Random(seed)
    return " ".join(f"{r.choice(WORDS)}{r.randint(0, 999)}" for _ in range(n_words))


def post(url, body, stream):
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        if not stream:
            out = json.loads(resp.read())
            return time.perf_counter() - t0, out["usage"]["prompt_tokens"]
        for line in resp:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                return time.perf_counter() - t0, None
    return time.perf_counter() - t0, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://glm52-agentx-api:8000")
    ap.add_argument("--model", default="zai-org/GLM-5.2-FP8")
    ap.add_argument("--lengths", type=int, nargs="+", default=[16000, 64000, 128000, 256000])
    ap.add_argument("--new-words", type=int, default=250)   # ~500 tokens with this vocabulary
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--new-words-list", type=int, nargs="*", default=None, help="sweep the suffix size at each length")
    a = ap.parse_args()
    print(f"{'ctx tokens':>10} {'warm s':>8} {'cached TTFT ms (each)':>30}")
    for i, L in enumerate(a.lengths):
        prefix = text(L // 2, seed=1000 + i)            # ~2 tokens per word
        body = {"model": a.model, "prompt": prefix, "max_tokens": 1, "temperature": 0}
        warm, ntok = post(a.url, body, stream=False)
        for nw in (a.new_words_list or [a.new_words]):
            ttfts = []
            for k in range(a.repeats):
                b = dict(body, prompt=prefix + " " + text(nw, seed=50000 + 1000 * i + 10 * nw + k), stream=True)
                t, _ = post(a.url, b, stream=True)
                ttfts.append(t * 1000)
            print(f"{ntok:>10} {warm:8.1f} new~{2*nw:>5}tok {'  '.join(f'{t:7.0f}' for t in ttfts):>24}", flush=True)


if __name__ == "__main__":
    main()
