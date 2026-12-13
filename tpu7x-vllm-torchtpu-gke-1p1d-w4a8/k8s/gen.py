#!/usr/bin/env python3
"""Generate the w4a8 1P1D manifests for zzl-tpu-gke from the workdoc's shared_folder.

Keeps the vllm serve flags, the env ConfigMaps and the proxy settings exactly as in the
workdoc (shared_folder/servers.yaml, env-configmaps.yaml, proxy-client.yaml). Only the
cluster plumbing changes:
  * namespace w4a8; the two hosts of the zzl-np-tpuv7-8 2x2x2 slice each run as a
    standalone 2x2x1 (single-host TPU env overrides), P on PREFILL_NODE, D on DECODE_NODE;
  * image ubuntu:24.04 + the venv / code on NFS under /zzlfs/mtk/w4a8; weights streamed from
    gs://zzl-bucket/models/GLM-5.3 (runai_streamer) (same architecture / FP8 config / tokenizer as
    GLM-5.2-FP8), served under the name zai-org/GLM-5.2-FP8; dvfs p-state 7 added to LIBTPU_INIT_ARGS
    (the original images are not pullable from this project);
  * logs teed to /zzlfs/mtk/w4a8/logs.
"""
import copy
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "workdoc", "Mediatek_Ninja_workdoc", "shared_folder")
ROOT = "/zzlfs/mtk/w4a8"
NS = "w4a8"
PREFILL_NODE = os.environ.get("PREFILL_NODE", "gke-tpu-062a8a79-kdg4")
DECODE_NODE = os.environ.get("DECODE_NODE", "gke-tpu-062a8a79-2jf8")
IMAGE = "ubuntu:24.04"
# DOCENV=1: strict workdoc software environment (torch-tpu 0.1.1 + libtpu 0.0.47 venv, pure eed1342b): drops the
# torch-tpu 0.3.0 workarounds (deannotate flag, prefill chunk 4096, TORCH_TPU_TIER2_COMPILATION_CACHE).
DOCENV = os.environ.get("DOCENV") == "1"
VENV = "/opt/w4a8-venv-doc" if DOCENV else "/opt/w4a8-venv"
VENV_TAR = "w4a8-venv-doc.tar" if DOCENV else "w4a8-venv.tar"
CODE = "vllm-torchtpu-doc" if DOCENV else "vllm-torchtpu"
HCO = os.environ.get("HCO") == "1"  # P on campaign_pd_fp4_high_c_opt (DOCENV only)
assert not HCO or DOCENV
HCO_D = os.environ.get("HCO_D") == "1"  # D on campaign_pd_fp4_high_c_opt too (DOCENV only)
assert not HCO_D or DOCENV
HCO_DECODE_ENV = {
    # bit-exact decode levers of the branch (miliu, decode twin TP8 DCP8 MTP-3)
    "TPU_MLA_GATHER_READ_RING": "4",                # SC KV gather keeps 4 atoms' row reads in flight (+0.9% T_mix)
    "TPU_DCP_MLA_MIXED_FUSED_PREP": "1",            # one fused window-prep call per indexer layer (~6 us)
    "TPU_SC_TOPK_ROW_SCHEDULE": "1",                # SparseCore top-k rows to subcores by length (ragged decode rows)
    # lossy (int8 + f32 scale header over ICI), like the DCP combine wire already on: gate on pd_gate
    "TPU_FUSED_OPROJ_AR_WIRE": "int8",              # o_proj all-reduce inter-chip reduce-scatter stage
    "TPU_MOE_TP_DECODE_AR_WIRE": "int8",            # MoE output reduce-scatter inter-chip stage
}
HCO_PREFILL_ENV = {
    "TPU_OFFLOAD_LOAD_INFLIGHT_BLOCKS": "32",       # paced host-tier loads (+4.6% tok/s on the c54 recipe, n=3 vs 4)
    "TPU_DCP_INDEXER_A2A_SPLIT": "2",               # indexer candidate exchange in 2 pieces under the top-k chain
    "TPU_PREFILL_QB_ABSORB_UNDER_INDEXER": "merge", # run the q_b absorb inside the indexer's SparseCore waits
    "TPU_DCP_MLA_MIXED_BATCH": "32",                # sparse MLA grid step 32 tokens
    "TPU_PREFILL_GATHER_LIVE_WRITES": "1",          # window gather writes only live streams
    "TPU_SC_TOPK_ROW_SCHEDULE": "1",                # SparseCore top-k rows to subcores by length
}

NFS_VOL = {"name": "zzlfs", "nfs": {"server": "10.128.0.30", "path": "/zzlfs"}}
NFS_MOUNT = {"name": "zzlfs", "mountPath": "/zzlfs"}

# GKE injects multi-host values for the 2x2x2 slice; make each host a standalone 2x2x1.
SINGLE_HOST_ENV = {
    "TPU_TOPOLOGY": "2x2x1",
    "TPU_ACCELERATOR_TYPE": "tpu7x-8",
    "TPU_HOST_BOUNDS": "1,1,1",
    "HOST_BOUNDS": "1,1,1",
    "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1",
    "CHIPS_PER_HOST_BOUNDS": "2,2,1",
    "TPU_WORKER_ID": "0",
    "TPU_WORKER_HOSTNAMES": "localhost",
    # same style as the multi-host 2x2x2 env (PROCESS_BOUNDS 1,1,2), one process per host here
    "TPU_SKIP_MDS_QUERY": "1",
    "TPU_PROCESS_BOUNDS": "1,1,1",
    "TPU_CHIPS_PER_PROCESS_BOUNDS": "2,2,1",
    "TPU_VISIBLE_DEVICES": "0,1,2,3",
}

PRELUDE = r"""set -euo pipefail
mkdir -p {root}/logs
exec > >(tee -a {root}/logs/{role}-$(date -u +%m%d-%H%M).log) 2>&1
echo "== {role} start $(date -u +%T) on $(cat /etc/hostname) node=$NODE_NAME"
sysctl -w vm.max_map_count=8388608 net.core.somaxconn=65535 || true
f=/sys/module/vfio_iommu_type1/parameters/dma_entry_limit; [ -f $f ] && echo 2000000 > $f || true
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq python3.12 libpython3.12 curl ca-certificates procps libibverbs1 librdmacm1 ibverbs-providers libnuma1 >/dev/null
mkdir -p {venv} && tar -C {venv} -xf {root}/{venv_tar}
source {venv}/bin/activate
mkdir -p /workspace && ln -sfn {root}/{code} /workspace/vllm-torchtpu
env | grep -E '^(TPU_TOPOLOGY|TPU_HOST_BOUNDS|TPU_WORKER|TPU_ACCELERATOR|TPU_PROCESS_ADDRESSES|TPU_VISIBLE_CHIPS|TPU_PROCESS_BOUNDS)=' | sort || true
"""


CACHE_IO = r"""C={root}/cache/{role}-compile-cache-docenv{suffix}.tar
SEED={root}/cache/{role}-compile-cache-docenv.tar
mkdir -p /compile-cache {root}/cache
if [ ! -f "$C" ] && [ -f "$SEED" ]; then echo "== $C missing, seeding from $SEED"; S="$SEED"; else S="$C"; fi
if [ -f "$S" ]; then
  t0=$(date +%s); echo "== restore compile cache $S"
  tar -C /compile-cache -xf "$S" && echo "== restored in $(( $(date +%s) - t0 ))s: $(du -sh /compile-cache | cut -f1)"
else
  echo "== no compile cache at $C, cold compile"
fi
(
  until curl -sf -m 5 http://127.0.0.1:{port}/health >/dev/null; do sleep 30; done
  sleep 120; t0=$(date +%s)
  # tar exits 1 when a file changed while read (the server keeps writing the cache under load): keep the archive
  tar -C /compile-cache --warning=no-file-changed -cf "$C.new" .; rc=$?
  [ $rc -le 1 ] && mv -f "$C.new" "$C" \
    && echo "== saved compile cache to $C in $(( $(date +%s) - t0 ))s ($(du -sh "$C" | cut -f1), tar rc $rc)"
) &
"""


def load_all(name):
    with open(os.path.join(SRC, name)) as f:
        return [d for d in yaml.safe_load_all(f) if d]


def serve_part(args0: str) -> str:
    """The workdoc's container script from `ulimit` on (ray start + exec vllm serve)."""
    i = args0.index("ulimit")
    body = args0[i:]
    return body.replace("/root/.cache/huggingface/zai-org/GLM-5.2-FP8\n", "/root/.cache/huggingface/zai-org/GLM-5.2-FP8\n", 1)


def patch_server(pod, node):
    role = pod["metadata"]["labels"]["role"]
    spec = pod["spec"]
    spec["nodeSelector"] = {
        "cloud.google.com/gke-nodepool": "zzl-np-tpuv7-8",
        "kubernetes.io/hostname": node,
        # GKE Warden requires these on TPU pods; the node labels are the 2x2x2 slice's
        "cloud.google.com/gke-tpu-accelerator": "tpu7x",
        "cloud.google.com/gke-tpu-topology": "2x2x2",
    }
    spec["tolerations"] = [
        {"key": "google.com/tpu", "operator": "Exists", "effect": "NoSchedule"},
        {"key": "cloud.google.com/gke-queued", "operator": "Exists", "effect": "NoSchedule"},
    ]
    spec["priorityClassName"] = "w4a8-preempt"  # > glm52-d (zzl-tpu-workload-high 1100): preempt it instead of deleting
    spec.pop("initContainers", None)
    c = spec["containers"][0]
    c["image"] = IMAGE
    body = serve_part(c["args"][0])
    # weights streamed straight from GCS (user request): runai_streamer on gs://, no copy, no gcsfuse
    body = body.replace("mkdir -p /root/.cache/huggingface/zai-org\n", "")
    body = re.sub(r"ln -sfn /weights [^\n]*\n", "", body)
    body = body.replace("exec vllm serve /root/.cache/huggingface/zai-org/GLM-5.2-FP8 \\\n",
                        "exec vllm serve gs://zzl-bucket/models/GLM-5.3 --load-format runai_streamer \\\n")
    body = body.replace("--safetensors-load-strategy prefetch ", "")
    if role == "decode" and os.environ.get("K4") == "1":
        # 12-12: MTP k=4 with the InferenceX golden acceptance length for k=4 (3.33). D step ~= 12 ms HBM-bound
        # FP4 MoE (fixed) + ~13 ms rest; more tokens per step amortize the MoE (lossless, AL per infx golden file).
        k3 = '"num_speculative_tokens":3,"rejection_sample_method":"synthetic","synthetic_acceptance_length":2.99'
        assert k3 in body
        body = body.replace(k3, '"num_speculative_tokens":4,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.33')
    if os.environ.get("PROFILE") == "1":
        # torch_tpu profiler armed (idle until POST /start_profile); traces land on NFS
        body = body.replace("exec vllm serve gs://zzl-bucket/models/GLM-5.3 --load-format runai_streamer \\\n",
                            "exec vllm serve gs://zzl-bucket/models/GLM-5.3 --load-format runai_streamer \\\n"
                            "  --profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"%s/prof/%s\"}' \\\n" % (ROOT, role))
    if role == "prefill" and DOCENV:
        # 12-10: with the workdoc stack P idled at ~883 GiB RSS (590 GiB CPU tier) and was OOM-killed at the 900 Gi
        # limit during warmup; user chose to shrink the tier 590 -> 550 GiB.
        assert '"cpu_bytes_to_use":633507676160' in body
        body = body.replace('"cpu_bytes_to_use":633507676160', '"cpu_bytes_to_use":%d' % (550 * 1024**3))
    cache_io = ""
    if DOCENV:
        # Persist the compile caches across pod restarts. The workdoc's cache env vars
        # (VLLM_CACHE_ROOT, TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT, TORCHINDUCTOR_CACHE_DIR) all point
        # under /compile-cache (pod-local disk). Running them straight off NFS cost ~140 GB of host RAM
        # per host before, and P has ~34 GiB headroom, so: the store is a tar on NFS under
        # {ROOT}/cache, restored before vllm starts and re-saved (tmp + mv) 2 min after /health is up.
        port = 8000 if role == "prefill" else 7200
        suffix = "-k4" if (role == "decode" and os.environ.get("K4") == "1") else ""
        if (role == "prefill" and HCO) or (role == "decode" and HCO_D):
            suffix = "-hco"
        cache_io = CACHE_IO.format(root=ROOT, role=role, port=port, suffix=suffix)
    code = CODE
    if (role == "prefill" and HCO) or (role == "decode" and HCO_D):
        # 12-12: P only runs miliu's campaign_pd_fp4_high_c_opt (bc3c3db5f0, eed1342b + 27 commits: paced host-tier
        # loads, indexer exchange split, sparse-MLA window/gather levers). D keeps eed1342b. The venv's editable .pth
        # points at vllm-torchtpu-doc/src; repoint it in this pod's private copy of the venv.
        code = "vllm-torchtpu-hco"
        pth = "%s/lib/python3.12/site-packages/__editable__.vllm_torchtpu_core-0.1.dev2715+geed1342bb.pth" % VENV
        cache_io = ("echo %s/%s/src > %s\npython -c 'import vllm_torchtpu; print(\"== vllm_torchtpu from\", vllm_torchtpu.__file__)'\n"
                    % (ROOT, code, pth)) + cache_io
    c["args"] = [PRELUDE.format(root=ROOT, role=role, venv=VENV, venv_tar=VENV_TAR, code=code) + cache_io + body]
    env = [e for e in c.get("env", []) if e["name"] not in SINGLE_HOST_ENV]
    env += [{"name": k, "value": v} for k, v in SINGLE_HOST_ENV.items()]
    env.append({"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}})
    c["env"] = env
    mounts = [m for m in c["volumeMounts"] if m["name"] not in ("code", "weights")]
    c["volumeMounts"] = mounts + [NFS_MOUNT]
    vols = [v for v in spec["volumes"] if v["name"] not in ("code", "weights")]
    # The workdoc keeps decode's compile cache in RAM (their boot disk is ~95 GB). Here it reached 134 GiB of
    # unevictable shmem and, with ~754 GiB of compile-time worker RSS, OOM-killed decode at the 900 Gi limit.
    # Our TPU nodes have ~364 GB of ephemeral disk, so use a disk-backed emptyDir.
    vols = [{"name": "cache", "emptyDir": {}} if v["name"] == "cache" else v for v in vols]
    spec["volumes"] = vols + [NFS_VOL]
    return pod


def patch_proxy(pod):
    spec = pod["spec"]
    spec["nodeSelector"] = {"cloud.google.com/gke-nodepool": "default-pool"}
    spec.pop("initContainers", None)
    c = spec["containers"][0]
    c["image"] = IMAGE
    c["resources"]["requests"] = {"cpu": "2", "memory": "4Gi"}  # default-pool is small; limits as in the workdoc
    if os.environ.get("D_INFLIGHT"):
        # 12-12: D step = ~12 ms HBM-bound FP4 MoE + ~13 ms rest that grows with batch; a lower decode admission
        # cap trades throughput for P90 TPOT (target <= 9 ms).
        for e in c["env"]:
            if e["name"] == "PROXY_DECODE_MAX_INFLIGHT":
                e["value"] = os.environ["D_INFLIGHT"]
    m = re.search(r"exec python3 .*", c["args"][0], re.S)
    c["args"] = [PRELUDE.format(root=ROOT, role="proxy", venv=VENV, venv_tar=VENV_TAR, code=CODE) + m.group(0).replace("exec python3 ", "exec python ")]
    c["env"] = c.get("env", []) + [{"name": "NODE_NAME", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}}]
    c["volumeMounts"] = [NFS_MOUNT]
    spec["volumes"] = [NFS_VOL]
    return pod


def main():
    out = []
    out.append({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NS}})
    out.append({"apiVersion": "scheduling.k8s.io/v1", "kind": "PriorityClass", "metadata": {"name": "w4a8-preempt"},
                "value": 1200, "preemptionPolicy": "PreemptLowerPriority", "globalDefault": False,
                "description": "w4a8 FP4 1P1D repro; preempts the glm52-d pods on zzl-np-tpuv7-8"})
    cms = load_all("env-configmaps.yaml")
    for cm in cms:  # user request: add dvfs p-state 7 on top of the workdoc env
        if cm["metadata"]["name"] == "glm-pd-env-common":
            cm["data"]["LIBTPU_INIT_ARGS"] = cm["data"]["LIBTPU_INIT_ARGS"].strip() + " --xla_tpu_dvfs_p_state=7"
            if DOCENV:
                continue
            # libtpu 0.0.53.2 (needed by torch-tpu 0.3.0) rejects a pallas_call scheduling-annotation group "with gaps"
            # that libtpu 0.0.47 accepted; XLA's own suggested escape hatch
            cm["data"]["LIBTPU_INIT_ARGS"] += " --xla_tpu_scheduling_annotation_deannotate_unsupported_groups=true"
            # torch-tpu 0.3.0 reads TORCH_TPU_TIER2_COMPILATION_CACHE (0.1.1: ..._INTERNAL_TIER2_...); unset it
            # defaults to /dev/shm/torch_tpu_cache, i.e. RAM. Keep it on the disk-backed compile cache.
            cm["data"]["TORCH_TPU_TIER2_COMPILATION_CACHE"] = "/compile-cache/torch_tpu_cache"
        if cm["metadata"]["name"] == "glm-pd-env-decode" and os.environ.get("WIRE8") == "1":
            # 12-12: halve the inter-chip bytes of the decode DCP online-LSE combine (~3 ms / 25 ms step).
            # Lossy (int8 + f32 scale per token-head row): gate on pd_gate / accuracy.
            assert cm["data"].get("TPU_DCP_ONLINE_LSE_COMBINE_WIRE") == "bf16"
            cm["data"]["TPU_DCP_ONLINE_LSE_COMBINE_WIRE"] = "int8"
        if cm["metadata"]["name"] == "glm-pd-env-decode" and os.environ.get("K4") == "1":
            # k=3 values were seqs x 4 tokens (2/12/20/24 seqs) and seqs x 3 drafts; rescale to k=4.
            assert cm["data"]["TPU_TOKEN_BUCKET_EXTRA"] == "8,48,80,96"
            assert cm["data"]["TPU_SAMPLER_VERIFY_TRIM_ROWS"] == "32,48,60,72"
            cm["data"]["TPU_TOKEN_BUCKET_EXTRA"] = "8,64,104,120"  # must be multiples of dcp_size 8
            cm["data"]["TPU_SAMPLER_VERIFY_TRIM_ROWS"] = "44,64,80,96"
            cm["data"]["TPU_MLA_GATHER_EARLY_DMA_MAX_TOKENS"] = "128"  # 96 = full k=3 batch; k=4 full batch is 120
        if cm["metadata"]["name"] == "glm-pd-env-decode" and HCO_D:
            for k, v in HCO_DECODE_ENV.items():
                if k.endswith("_WIRE"):
                    assert cm["data"].get(k) == "bf16", k
                else:
                    assert k not in cm["data"], k
                cm["data"][k] = v
        if cm["metadata"]["name"] == "glm-pd-env-prefill" and HCO:
            for k, v in HCO_PREFILL_ENV.items():
                assert k not in cm["data"], k
                cm["data"][k] = v
        if cm["metadata"]["name"] == "glm-pd-env-prefill" and not DOCENV:
            # libtpu 0.0.53.2 still fails on the streamindex top-k TC/SC chunk-overlap scheduling groups (the
            # deannotate flag above does not cover it); chunk = MBT 4096 keeps every prefill compile size at one
            # chunk, i.e. no groups. Decode (MBT 256) is a single chunk already.
            cm["data"]["TPU_STREAMIDX_CHUNK_TOKENS"] = "4096"
    out += cms
    for d in load_all("servers.yaml"):
        if d["kind"] == "Pod":
            role = d["metadata"]["labels"]["role"]
            d = patch_server(d, PREFILL_NODE if role == "prefill" else DECODE_NODE)
        out.append(d)
    proxy = [d for d in load_all("proxy-client.yaml") if d["metadata"]["labels"].get("role") == "proxy"][0]
    out.append(patch_proxy(proxy))
    for d in out:
        if d["kind"] not in ("Namespace", "PriorityClass"):
            d["metadata"]["namespace"] = NS
    default = "glm-pd-w4a8-doc.yaml" if DOCENV else "glm-pd-w4a8.yaml"
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, default)
    with open(target, "w") as f:
        f.write("# Generated by gen.py from workdoc shared_folder; see gen.py docstring for the changes.\n")
        yaml.safe_dump_all(out, f, sort_keys=False, width=1 << 20)
    print(target)


if __name__ == "__main__":
    main()
