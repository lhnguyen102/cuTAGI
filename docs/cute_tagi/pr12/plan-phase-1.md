# PR12 phase 1: fuse act/add into the GEMM epilogue

design: sec 2 (fused jcb), 5.2 (GemmEpi), 5.6 (passes), 11.3 · depends: pr07, pr09 · branch: cute/pr12

## Changes from earlier PRs
- C27: the kernel column of net.graph() is Plan::kernel(node); return "fused into #n" there. a
  plan with keep_edges must not fuse away an edge that inspect reads
- C4: B1 = benchmarks/stealth/b1_legacy_step.py workloads (ResNet-18 from tagi_resnet_model,
  TAGI_FNN MLP, B=128, random batches, 10 + 50 steps); time the stealth nets on the same inputs
- C8: the tuner picks cuBLAS for most large GEMMs. the fused act must also run there:
  finish_parts in moment_gemm.cu is its epilogue (bias, var scale)
- C19: the epilogue calls act_at(act, mu, var, index) from src/kern/act_math.h; index = row-major
  index of the output (EvenExp reads its parity), var out comes from act_at
- C26: primitives copy where pr06.2 left them simple: cat copies its inputs (producers could
  write into its slices), view backward copies the delta (Reshape: a copy; Slice: zero + copy
  into the input delta), Add backward copies dout to both inputs, and a fan-out sum adds each
  later reader's scratch slot. candidates for passes here or later; measure first

## Objective
the Planner removes the separate activation and add passes by fusing them into the MomentGemm
epilogue, with results unchanged within D2.

## Scope
in:
- GemmEpi act + jcb_out (forward), jcb in bwd_in (backward)
- Planner passes: fuse_act_into_gemm, fuse_affine_chain (add, mul_const after a GEMM)
- graph() shows "fused into #n"
- `TAGI_FUSE=off` env switch for bisecting
out: BN fusion (later), new layers

## Files
```
stealth/
├── include/stealth/kern/moment_gemm.h  + GemmEpi act, jcb_out; bwd_in jcb
├── src/kern/cuda/moment_gemm.cu     + act epilogue
├── src/kern/cpu/moment_gemm.cpp     + act epilogue
└── src/plan_passes.cpp              NEW  fuse_act_into_gemm, fuse_affine_chain
test/stealth/nets/test_fusion.py     NEW
docs/cute_tagi/pr12/results.md       NEW  ms/iter, launches
```

## Seams to test at
- Net interface: full suite with fusion on and off
- Planner internal seam: graph() json (fused node count)

## Expected results
- full suite passes with TAGI_FUSE=on and off; fused vs unfused within D2
- MNIST MLP: kernel launches per step down by the number of acts (graph count)
- ms/iter recorded for MNIST MLP, ResNet-18 CIFAR, fineweb L4 (vs pr01.3 B1)

## Validation
```
python -m test.stealth.main                 (fusion on)
TAGI_FUSE=off python -m test.stealth.main
test/stealth/nets/test_fusion.py            fused == unfused, launch counts
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main && TAGI_FUSE=off python -m test.stealth.main
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
