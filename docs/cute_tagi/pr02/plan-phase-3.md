# PR02 phase 3: Tuner + split-K + B2 benchmark

design: sec 5.3, D3, D16, D20 · depends: pr02.2 · branch: cute/pr02

## Changes from earlier PRs
none

## Objective
each MomentGemm shape runs its fastest Cfg, picked once and cached, without changing results
beyond D2 and without breaking determinism.

## Scope
in:
- `tune/registry.h`: ~8-12 FP32 Cfg (tiles 64-128, stages 2-3, split-K 1/2/4), filtered by smem
- split-K through a workspace, fixed reduction order, no atomics
- `tune/tuner.h`: OpKey (op, M, N, K, layout, dtype, sm); 1 warmup + 3 timed runs on scratch
  outputs; cache `~/.cache/tagi/sm86.json`; `TAGI_TUNE=off` -> default Cfg;
  `no_split_k` flag on the key (used by the readout, D20)
- legacy cuBLAS 3-GEMM path as one candidate (floor)
- `test/stealth/cpp/test_tuner.cpp` (gtest, target `stealth_tests`): cache write/read, off mode
out: TF32 candidates, implicit-GEMM conv candidates (pr12.2)

## Files
```
stealth/
├── include/stealth/kern/{moment_gemm,provider}.h  + Cfg argument
├── include/stealth/tune/
│   ├── registry.h                   NEW  Cfg list per op
│   └── tuner.h                      NEW  OpKey, pick, cache
├── src/tune/tuner.cpp               NEW
├── src/kern/cuda/moment_gemm.cu     + split-K workspace, Cfg templates
└── src/kern/cuda/cublas_ref.cu      NEW  legacy 3-GEMM candidate
CMakeLists.txt                       + target stealth_tests (gtest)
test/stealth/
├── cpp/test_tuner.cpp               NEW
└── kern/test_moment_gemm.py         + every Cfg, split-K, beta=1
docs/cute_tagi/pr02/b2_results.md    NEW
```

## Seams to test at
- Tuner interface `pick(OpKey, run_candidate)` with a fake run_candidate (gtest)
- kern:: interface with every registry Cfg forced (V0)

## Expected results
- every Cfg == ref64 within D2 on phase 2 shapes
- split-K run twice -> bit-equal
- accumulate kernel (beta=1) after tuning == single run (scratch outputs work)
- B2: tuned ms/call <= legacy cuBLAS path on each of the 5 shapes

## Validation
```
test/stealth/kern/test_moment_gemm.py   + loop over registry Cfg, split-K determinism, beta=1
build/stealth_tests                     tuner cache + off mode
benchmarks/stealth/b2_moment_gemm.py    default | tuned | legacy cuBLAS, ms/call
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
./build/stealth_tests
python -m test.stealth.main -k moment_gemm
TAGI_TUNE=off python -m test.stealth.main -k moment_gemm
python benchmarks/stealth/b2_moment_gemm.py > docs/cute_tagi/pr02/b2_results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
