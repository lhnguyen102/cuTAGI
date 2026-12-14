"""Print B1 tables: legacy GPU time per kernel group, in ms/iter and %.

Usage: python benchmarks/stealth/nsys_summary.py out/b1
Reads <model>.sqlite (nsys export), <model>_timing.json (plain run) and
<model>_nsys_timing.json (the profiled run) for each model that
b1_legacy_profile.sh wrote.
"""

import glob
import json
import os
import re
import sqlite3
import sys

# First match wins. Patterns follow the legacy kernel names in src/*.cu and
# the kernels cuBLAS launches for the Linear layer (sgemm, splitKreduce, and
# cutlass::Kernel2, whose short name is "Kernel2").
KERNEL_GROUPS = [
    ("conv", r"^conv2d_|^permute_delta_cuda$|^permmute_jacobian_cuda$"),
    (
        "linear",
        r"sgemm|^splitKreduce_kernel$|^Kernel2$|^linear_|^square_kernel$"
        r"|^scale_delta_kernel$|^var_plus_mu_sq_kernel$|^add_bias_kernel$",
    ),
    (
        "BN",
        r"^batchnorm2d_|^running_mean_var_cuda$|^(dual_)?sum_reduction$",
    ),
    ("act", r"relu|sigmoid|tanh|softplus"),
    ("pool", r"^avgpool2d_|^maxpool2d_"),
    ("update", r"^device_(weight|bias)_update$"),
]
COPY_GROUP = "memcpy/memset"
GROUP_ORDER = [name for name, _ in KERNEL_GROUPS] + [COPY_GROUP, "other"]


def kernel_group(kernel_name):
    for name, pattern in KERNEL_GROUPS:
        if re.search(pattern, kernel_name):
            return name
    return "other"


def group_ms(sqlite_path):
    db = sqlite3.connect(sqlite_path)
    total_ns = dict.fromkeys(GROUP_ORDER, 0)
    for kernel_name, ns in db.execute(
        "SELECT s.value, SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k"
        " JOIN StringIds s ON s.id = k.shortName GROUP BY s.value"
    ):
        total_ns[kernel_group(kernel_name)] += ns
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        (ns,) = db.execute(f"SELECT SUM(end - start) FROM {table}").fetchone()
        total_ns[COPY_GROUP] += ns or 0
    return {name: ns / 1e6 for name, ns in total_ns.items()}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def print_table(out_dir, model):
    plain = load_json(os.path.join(out_dir, f"{model}_timing.json"))
    profiled = load_json(os.path.join(out_dir, f"{model}_nsys_timing.json"))
    ms_by_group = group_ms(os.path.join(out_dir, f"{model}.sqlite"))
    gpu_ms = sum(ms_by_group.values())
    iters = profiled["iters"]
    busy_ms = gpu_ms / iters
    named_share = 100 * (1 - ms_by_group["other"] / gpu_ms)
    print(f"{model}  B={plain['batch_size']}  {iters} iters")
    print(
        f"plain run: {plain['ms_mean']:.2f} ms/iter mean,"
        f" {plain['ms_p90']:.2f} p90"
    )
    print(
        f"nsys run:  {profiled['ms_mean']:.2f} ms/iter mean, GPU busy"
        f" {busy_ms:.2f} ({100 * busy_ms / profiled['ms_mean']:.1f}%)"
    )
    print(f"named groups (all but other): {named_share:.1f}% of GPU time\n")
    print("| group | ms/iter | % GPU |")
    print("|---|---:|---:|")
    for name in GROUP_ORDER:
        ms = ms_by_group[name]
        print(f"| {name} | {ms / iters:.3f} | {100 * ms / gpu_ms:.1f} |")
    print()


if __name__ == "__main__":
    out_dir = sys.argv[1]
    for path in sorted(glob.glob(os.path.join(out_dir, "*.sqlite"))):
        print_table(out_dir, os.path.basename(path)[: -len(".sqlite")])
