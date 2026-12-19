"""Time the CUDA MomentGemm ops, ms per call (design sec 6, B2).

Run from the repository root:
    python benchmarks/stealth/b2_moment_gemm.py
"""

import os
import sys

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


def median_ms(op, M, N, K):
    return np.median(
        [
            _kern.moment_gemm_ms_per_call(op, M, N, K, CALLS_PER_REPEAT)
            for _ in range(REPEATS)
        ]
    )


def main():
    print(f"{'(M, N, K)':<20}" + "".join(f"{op:>10}" for op in OPS))
    for shape in SHAPES_MNK:
        cells = "".join(f"{median_ms(op, *shape):>10.3f}" for op in OPS)
        print(f"{str(shape):<20}{cells}")


if __name__ == "__main__":
    main()
