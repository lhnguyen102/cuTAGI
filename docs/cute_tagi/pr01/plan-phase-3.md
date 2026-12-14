# PR01 phase 3: B1 legacy profile

design: sec 6 (B1) · depends: pr01.1 · branch: cute/pr01

## Changes from earlier PRs
none

## Objective
pin legacy ms/iter and the kernel-time breakdown that the rebuild must beat (V5), before any
stealth kernel exists.

## Scope
in:
- `benchmarks/stealth/b1_legacy_profile.sh`: plain + nsys runs of b1_legacy_step.py (C4):
  ResNet-18 CIFAR (B=128) and the mnist_bench.py MLP, 50 iters after 10 warmup
- `benchmarks/stealth/nsys_summary.py`: nsys sqlite -> table of kernel groups
  (conv, linear GEMM, BN, act, pool, update, memcpy, other) in ms/iter and %
- `docs/cute_tagi/pr01/b1_results.md`: the two tables + GPU, CUDA, commit
out: fineweb (numbers exist, design sec 6), any optimisation

## Files
```
benchmarks/stealth/
├── __init__.py                      NEW
├── b1_legacy_step.py                NEW  timed train step, cudaProfilerApi range (C4)
├── b1_legacy_profile.sh             NEW
└── nsys_summary.py                  NEW
docs/cute_tagi/pr01/b1_results.md    NEW
```

## Seams to test at
- none (measurement only)

## Expected results
- ResNet-18 CIFAR and MNIST MLP: ms/iter mean and p90 over 50 iters, kernel groups summing to
  >= 95% of GPU time
- these numbers become the V5 baselines in pr12.3

## Validation
- run twice; ms/iter of the two runs within 3%

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
bash benchmarks/stealth/b1_legacy_profile.sh          # writes out/b1/*.nsys-rep + sqlite
python benchmarks/stealth/nsys_summary.py out/b1      # prints both tables
docs/cute_tagi/pr01/b1_results.md committed
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
