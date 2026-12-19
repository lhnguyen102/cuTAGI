# PR02 phase 2: CUDA CuTe MomentGemm FP32, V0

design: sec 5.2 (CuTe), D5, D8 · depends: pr02.1 · branch: cute/pr02

## Changes from earlier PRs
- C3: pass abs_a_abs_b_row = max over k, n of |mu_a[m,k] mu_b[k,n]|, shape (M, 1);
  helper: `tolerance.largest_product_per_row(a, b)`
- C5: MomentsView is a plain strided struct; moment_gemm.cu builds cute::Tensor from its strides

## Objective
the CUDA adapter of MomentGemm: one CuTe kernel per op with both accumulators, matching the CPU
adapter and ref64. this is the kernel Linear, Conv2d and attention will share.

## Scope
in:
- `kern/cuda/moment_gemm.cu`: TiledCopy cp.async + 2 stages, FMA TiledMMA (FP32 SIMT),
  register transform (mu_a^2, mu_b^2 + var_b), bias epilogue; one default Cfg
  (BM=128, BN=64, BK=8)
- provider dispatch: `_kern` takes device="cpu" | "cuda"
out: TF32 (pr12.2), split-K and other Cfg (phase 3), act/jcb epilogue (pr12.1)

## Files
```
stealth/
├── include/stealth/kern/provider.h  NEW  cpu | cuda dispatch
├── src/kern/cuda/moment_gemm.cu     NEW  CuTe kernel, default Cfg
└── bindings/kern.cpp                + device arg
test/stealth/kern/test_moment_gemm.py + cuda, tile tails, determinism
benchmarks/stealth/b2_moment_gemm.py NEW
```

## Seams to test at
- kern:: interface via `_kern`, both providers (2 adapters: the seam is now real)

## Expected results
- cuda == cpu == ref64 within D2 on phase 1 shapes + tile tails: (129,65,9) (128,64,8) (1,1,1)
- cuda run twice -> bit-equal
- ms/call for 5 shapes recorded (not gated): (1024,768,768) (1024,3072,768) (1024,768,3072)
  (128,100,784) (8192,64,576)

## Validation
```
test/stealth/kern/test_moment_gemm.py    + cuda cases, tile tails, determinism
benchmarks/stealth/b2_moment_gemm.py     ms/call table (default Cfg)
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k moment_gemm            # cpu + cuda, all pass
python benchmarks/stealth/b2_moment_gemm.py           # prints table
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
