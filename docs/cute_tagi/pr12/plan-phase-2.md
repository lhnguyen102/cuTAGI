# PR12 phase 2: implicit-GEMM conv, TF32

design: sec 5.2 (Conv2d step 2, TF32 atom), 5.3 · depends: pr12.1 · branch: cute/pr12

## Changes from earlier PRs
- C5: MomentsView is a plain 2-stride struct without CuTe; it cannot express im2col. build the
  implicit im2col cute::Layout in moment_gemm.cu from the conv geometry
- C8: cuBLAS beats the FP32 CuTe kernel on most large shapes. the implicit conv competes with
  explicit im2col + cuBLAS. TF32 needs a cuBLAS TF32 candidate too (cublasSetMathMode)
- C24: test_v4_mnist is marked slow: it runs only with --slow

## Objective
Conv2d stops materialising the im2col buffer, and TF32 tensor cores become an opt-in tuner
dtype, both without changing FP32 results.

## Scope
in:
- im2col as a CuTe layout over x (no buffer) = new tuner candidates for conv OpKeys
- SM80 TF32 16x8x8 MMA atom Cfg; net.set_tf32(on) (or env TAGI_TF32=1 in tests) selects dtype
  tf32 in the OpKey
out: bf16, fused attention

## Files
```
stealth/
├── src/kern/cuda/moment_gemm.cu     + implicit im2col cute::Layout, implicit conv, TF32 atom
├── include/stealth/tune/registry.h  + conv + tf32 candidates
└── src/net.cpp                      + set_tf32
pytagi/stealth/sequential.py         + set_tf32
test/stealth/
├── kern/test_moment_gemm.py         + implicit conv cases
└── layers/test_conv2d.py            + implicit == explicit
```

## Seams to test at
- kern:: interface (V0) with implicit-GEMM candidates forced
- Net interface: TF32 runs (curve band only; D2 is for FP32)

## Expected results
- implicit-GEMM conv == explicit im2col within D2 (FP32), all pr07.1 cases
- conv peak memory: no im2col buffer (Plan report)
- TF32 off: bit-equal to before this phase for a fixed Cfg
- TF32 on: MNIST V4 accuracy within +-0.2%; fineweb L4 CE within +-0.02 (server run, Ha)

## Validation
```
test/stealth/kern/test_moment_gemm.py      + implicit conv candidates
test/stealth/layers/test_conv2d.py
TAGI_TF32=1 python -m test.stealth.main -k v4_mnist --slow
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k moment_gemm,conv2d
TAGI_TF32=1 python -m test.stealth.main -k v4_mnist --slow
TF32 fineweb run id + CE in pr12/results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
