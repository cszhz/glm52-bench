#!/usr/bin/env python3
"""Summarize one TPU device plane of an xplane.pb: XLA module (program) executions by name with count/total/mean,
and the top XLA ops inside the modules matching --module.
usage: xplane_steps.py FILE.xplane.pb [--device N] [--module REGEX] [--top K]"""
import argparse, collections, re, sys
sys.path.insert(0, "/zzlfs/mtk/w4a8/vllm-torchtpu-doc/src/vllm_torchtpu/tools")
import xplane_pb2
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--device", type=int, default=0)
ap.add_argument("--module", default=None); ap.add_argument("--top", type=int, default=30); ap.add_argument("--list-planes", action="store_true")
a = ap.parse_args()
xs = xplane_pb2.XSpace(); xs.ParseFromString(open(a.file, "rb").read())
planes = [p for p in xs.planes if p.name.startswith("/device:TPU:")]
if a.list_planes:
    for p in xs.planes: print(p.name, [l.name for l in p.lines])
    sys.exit()
p = [p for p in planes if p.name == f"/device:TPU:{a.device}"][0]
md = {k: v.name for k, v in p.event_metadata.items()}
lines = {l.name: l for l in p.lines}
mods = lines.get("XLA Modules"); ops = lines.get("XLA Ops")
agg = collections.defaultdict(list)
for e in mods.events: agg[md[e.metadata_id]].append(e.duration_ps / 1e9)
span = (max(e.offset_ps + e.duration_ps for e in mods.events) - min(e.offset_ps for e in mods.events)) / 1e9
busy = sum(sum(v) for v in agg.values())
print(f"{p.name}: span {span:.1f} ms, modules busy {busy:.1f} ms ({100*busy/span:.0f}%)")
for n, v in sorted(agg.items(), key=lambda kv: -sum(kv[1]))[:25]:
    print(f"  {sum(v):9.2f} ms  n={len(v):4d}  mean {sum(v)/len(v):8.3f} ms  {n[:110]}")
if a.module and ops:
    rx = re.compile(a.module)
    win = [(e.offset_ps, e.offset_ps + e.duration_ps) for e in mods.events if rx.search(md[e.metadata_id])]
    tot = collections.Counter(); cnt = collections.Counter()
    import bisect
    starts = [w[0] for w in win]
    for e in ops.events:
        i = bisect.bisect_right(starts, e.offset_ps) - 1
        if i >= 0 and e.offset_ps < win[i][1]:
            n = re.sub(r"(\.\d+)+", "", md[e.metadata_id].split(" = ")[0].lstrip("%")); n = re.sub(r"-t_\d+", "-t_N", n); tot[n] += e.duration_ps / 1e9; cnt[n] += 1
    T = sum((b - s) / 1e9 for s, b in win); print(f"\nops inside /{a.module}/: {len(win)} executions, {T:.2f} ms")
    for n, t in tot.most_common(a.top): print(f"  {t:9.3f} ms {100*t/T:5.1f}%  n={cnt[n]:5d}  {n[:100]}")
