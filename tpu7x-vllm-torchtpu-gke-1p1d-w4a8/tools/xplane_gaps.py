#!/usr/bin/env python3
"""Per-step device timeline: busy vs idle between XLA module executions on one TPU plane, and which module
follows the biggest idle gaps.  usage: xplane_gaps.py FILE.xplane.pb [--device N] [--anchor REGEX]"""
import argparse, collections, re, statistics, sys
sys.path.insert(0, "/zzlfs/mtk/w4a8/vllm-torchtpu-doc/src/vllm_torchtpu/tools"); import xplane_pb2
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--anchor", default=r"deepseek_v2_L\d+_split1_fwd"); a = ap.parse_args()
xs = xplane_pb2.XSpace(); xs.ParseFromString(open(a.file, "rb").read())
p = [p for p in xs.planes if p.name == f"/device:TPU:{a.device}"][0]
md = {k: v.name for k, v in p.event_metadata.items()}; L = {l.name: l for l in p.lines}
ev = sorted(((e.offset_ps, e.duration_ps, md[e.metadata_id]) for e in L["XLA Modules"].events))
rx = re.compile(a.anchor); anchors = [i for i, e in enumerate(ev) if rx.search(e[2])]
steps = []
for i, j in zip(anchors, anchors[1:]):
    seg = ev[i:j]; wall = (ev[j][0] - ev[i][0]) / 1e9; busy = sum(d for _, d, _ in seg) / 1e9
    gaps = collections.Counter()
    for (o1, d1, n1), (o2, _, n2) in zip(seg, seg[1:] + [ev[j]]):
        g = (o2 - o1 - d1) / 1e9
        if g > 0: gaps[re.sub(r"\(\d+\)", "", n2)] += g
    steps.append((wall, busy, len(seg), gaps))
W = statistics.median(s[0] for s in steps); B = statistics.median(s[1] for s in steps)
print(f"{len(steps)} steps: wall p50 {W:.2f} ms, device busy p50 {B:.2f} ms, idle {W - B:.2f} ms ({100 * (W - B) / W:.0f}%), programs/step {statistics.median(s[2] for s in steps)}")
tot = collections.Counter()
for s in steps: tot.update(s[3])
print("idle time before each program (mean per step):")
for n, g in tot.most_common(12): print(f"  {g / len(steps):7.3f} ms  before {n[:90]}")
