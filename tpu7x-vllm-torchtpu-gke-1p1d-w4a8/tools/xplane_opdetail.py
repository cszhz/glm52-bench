#!/usr/bin/env python3
"""Per-forward detail of ops whose normalized name matches --op inside the anchor module: full HLO text, count, us/forward.
usage: xplane_opdetail.py FILE --anchor REGEX --op REGEX [--top K]"""
import argparse, bisect, collections, re, sys
sys.path.insert(0, "/zzlfs/mtk/w4a8/vllm-torchtpu-doc/src/vllm_torchtpu/tools")
import xplane_pb2
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--anchor", required=True); ap.add_argument("--op", required=True)
ap.add_argument("--top", type=int, default=15); a = ap.parse_args()
xs = xplane_pb2.XSpace(); xs.ParseFromString(open(a.file, "rb").read())
p = [p for p in xs.planes if p.name == "/device:TPU:0"][0]
md = {k: v for k, v in p.event_metadata.items()}
L = {l.name: l for l in p.lines}; rx = re.compile(a.anchor); ro = re.compile(a.op)
win = sorted((e.offset_ps, e.offset_ps + e.duration_ps) for e in L["XLA Modules"].events if rx.search(md[e.metadata_id].name))
med = sorted(y - x for x, y in win)[len(win) // 2]; win = [w for w in win if w[1] - w[0] < 2 * med]; st = [w[0] for w in win]
def norm(n): return re.sub(r"-t_\d+", "-t_N", re.sub(r"(\.\d+)+", "", n.split(" = ")[0].lstrip("%")))
tot = collections.Counter(); cnt = collections.Counter()
for e in L["XLA Ops"].events:
    m = md[e.metadata_id]
    if not ro.fullmatch(norm(m.name)): continue
    i = bisect.bisect_right(st, e.offset_ps) - 1
    if i >= 0 and e.offset_ps < win[i][1]:
        key = (m.display_name or m.name)[:60] + " | " + (m.name.split(" = ", 1)[1] if " = " in m.name else "")[:200]
        tot[key] += e.duration_ps / 1e6; cnt[key] += 1
n = len(win); print(f"{n} forwards; total {sum(tot.values())/n:.1f} us/fwd over {len(tot)} distinct ops")
for k, t in tot.most_common(a.top): print(f"{t/n:8.1f} us/fwd  n/fwd={cnt[k]/n:5.1f}  {k}")
