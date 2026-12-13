#!/usr/bin/env python3
"""Compare two xplane.pb traces op-by-op, normalized per execution of the anchor module.
Prints per-module mean time and, for ops inside modules matching --module, the per-execution
time in A vs B (sorted by |B-A|).
usage: xplane_cmp.py A.xplane.pb B.xplane.pb [--device N] [--module REGEX] [--top K]"""
import argparse, bisect, collections, re, sys
sys.path.insert(0, "/zzlfs/mtk/w4a8/vllm-torchtpu-doc/src/vllm_torchtpu/tools")
import xplane_pb2

ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--device", type=int, default=0); ap.add_argument("--module", default=r"deepseek_v2_L\d+_split1_fwd")
ap.add_argument("--top", type=int, default=40); ap.add_argument("--module-a", default=None)
args = ap.parse_args()


def norm(n):
    n = re.sub(r"(\.\d+)+", "", n.split(" = ")[0].lstrip("%"))
    return re.sub(r"-t_\d+", "-t_N", n)


def load(path):
    xs = xplane_pb2.XSpace(); xs.ParseFromString(open(path, "rb").read())
    p = [p for p in xs.planes if p.name == f"/device:TPU:{args.device}"][0]
    md = {k: v.name for k, v in p.event_metadata.items()}
    lines = {l.name: l for l in p.lines}
    mods, ops = lines["XLA Modules"], lines.get("XLA Ops")
    rx = re.compile(args.module_a if (args.module_a and path == args.a) else args.module)
    magg = collections.defaultdict(list)
    for e in mods.events: magg[re.sub(r"_L\d+|\(\d+\)", "", md[e.metadata_id])].append(e.duration_ps / 1e6)
    win = sorted((e.offset_ps, e.offset_ps + e.duration_ps) for e in mods.events if rx.search(md[e.metadata_id]))
    med = sorted(b - s for s, b in win)[len(win) // 2]
    win = [w for w in win if w[1] - w[0] < 2 * med]  # drop prefill / compile outliers
    starts = [w[0] for w in win]; tot = collections.Counter()
    for e in ops.events if ops else []:
        i = bisect.bisect_right(starts, e.offset_ps) - 1
        if i >= 0 and e.offset_ps < win[i][1]: tot[norm(md[e.metadata_id])] += e.duration_ps / 1e6
    n = max(len(win), 1)
    return magg, {k: v / n for k, v in tot.items()}, n, sum(b - s for s, b in win) / 1e6 / n


ma, oa, na, ta = load(args.a); mb, ob, nb, tb = load(args.b)
print(f"anchor /{args.module}/: A n={na} mean {ta:.1f} us   B n={nb} mean {tb:.1f} us   diff {tb-ta:+.1f} us ({100*(tb-ta)/ta:+.1f}%)")
print("\nmodules (mean us, count):")
for k in sorted(set(ma) | set(mb), key=lambda k: -(sum(mb.get(k, [0])) + sum(ma.get(k, [0]))))[:20]:
    a = ma.get(k, []); b = mb.get(k, [])
    fa = f"{sum(a)/len(a):9.1f} n={len(a):4d}" if a else " " * 16; fb = f"{sum(b)/len(b):9.1f} n={len(b):4d}" if b else " " * 16
    print(f"  A {fa}  B {fb}  {k[:90]}")
print(f"\nops per anchor execution (us): A  B  B-A")
for k in sorted(set(oa) | set(ob), key=lambda k: -abs(ob.get(k, 0) - oa.get(k, 0)))[:args.top]:
    a = oa.get(k, 0); b = ob.get(k, 0)
    print(f"  {a:9.1f} {b:9.1f} {b-a:+9.1f}  {k[:90]}")
print(f"  {'':9} {'':9} {sum(ob.values())-sum(oa.values()):+9.1f}  (sum of all ops)")
