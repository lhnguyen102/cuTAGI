"""Time the CUDA MomentGemm ops, ms per call, as Markdown (design sec 6, B2).

Run from the repository root:
    python benchmarks/stealth/b2_moment_gemm.py
"""

import os
import sys
import tempfile

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(REPO_DIR, "build"))

import numpy as np
from cutagi_stealth import _kern

SHAPES_MNK = [
    (1024, 768, 768),
    (1024, 3072, 768),
    (1024, 768, 3072),
    (128, 100, 784),
    (8192, 64, 576),
]
OPS = ["fwd", "bwd_in", "bwd_par"]
REPEATS = 5
CALLS_PER_REPEAT = 50


def tuned_cfg(op, shape):
    _, cfg = _kern.moment_gemm_ms_per_call(op, *shape, 1)
    return cfg


def median_ms_by_cfg(op, shape, cfgs):
    """Interleaves the Cfgs, so that a clock change affects all of them."""
    runs = [
        [
            _kern.moment_gemm_ms_per_call(
                op, *shape, CALLS_PER_REPEAT, cfg=cfg
            )[0]
            for cfg in cfgs
        ]
        for _ in range(REPEATS)
    ]
    return dict(zip(cfgs, np.median(runs, axis=0)))


def main():
    default = _kern.moment_gemm_cfgs()[0]
    print("# B2: MomentGemm, ms per call\n")
    print(
        f"default = {default}, cuBLAS = the legacy method, one call per matrix"
        f" product. Median of {REPEATS} x {CALLS_PER_REPEAT} calls.\n"
    )
    print("| op | (M, N, K) | default | cuBLAS | tuned | tuned Cfg |")
    print("|---|---|---:|---:|---:|---|")
    for op in OPS:
        for shape in SHAPES_MNK:
            tuned = tuned_cfg(op, shape)
            # A tuned Cfg that is also a column is timed once, not twice.
            cfgs = list(dict.fromkeys([default, "cublas", tuned]))
            ms = median_ms_by_cfg(op, shape, cfgs)
            print(
                f"| {op} | {shape} | {ms[default]:.3f} | {ms['cublas']:.3f}"
                f" | {ms[tuned]:.3f} | {tuned} |"
            )


if __name__ == "__main__":
    # Tune from scratch instead of reading the picks in the user's ~/.cache.
    with tempfile.TemporaryDirectory() as cache_home:
        os.environ["XDG_CACHE_HOME"] = cache_home
        main()
