# PR02 phase 1: Moments + CPU MomentGemm, V0 vs ref64

design: sec 5.1, 5.2, D7, D8 · depends: pr01 · branch: cute/pr02

## Changes from earlier PRs
- C3: pass abs_a_abs_b_row = max over k, n of |mu_a[m,k] mu_b[k,n]|, shape (M, 1)

## Objective
the MomentGemm math exists once, in the CPU adapter, and matches the float64 reference.
this is the V0 oracle for the CUDA adapter in phase 2.

## Scope
in:
- `stealth/include/stealth/moments.h`: Shape, Moments {mu, var, cov=nullptr, shape},
  MomentsDelta, `Moments::bytes(Shape)`
- MomentsView with two layouts: row-major [M,K] and K-major weight [out,in] (no transpose)
- `kern/cpu/moment_gemm.cpp`: moment_gemm_fwd (+ bias), bwd_in (jcb = nullptr only), bwd_par;
  threaded loops, fp32 accumulate
- test binding `cutagi_stealth._kern` (numpy in, numpy out), tests only
- `test/stealth/ref64/moment_gemm.py`: the 3 formulas in numpy float64
out: CUDA (phase 2), GemmEpi act/jcb_out, tuner

## Files
```
stealth/
├── include/stealth/
│   ├── moments.h                    NEW  Shape, Moments, MomentsDelta
│   ├── moments_view.h               NEW  row-major, K-major weight
│   └── kern/moment_gemm.h           NEW  fwd, bwd_in, bwd_par
├── src/kern/cpu/moment_gemm.cpp     NEW
└── bindings/kern.cpp                NEW  _kern (tests only)
test/stealth/
├── ref64/moment_gemm.py             NEW
└── kern/test_moment_gemm.py         NEW
```

## Seams to test at
- `kern::moment_gemm_{fwd,bwd_in,bwd_par}` through `_kern` (the kern:: interface)

## Expected results
- cpu == ref64 within D2 on shapes (M,N,K): (1,1,1) (3,5,7) (127,33,65) (256,512,768) (1,10,784)
- monte carlo fwd, (4,3,5), 1e6 samples of A, B: mu, var inside 3 sigma of sample stats
- invariants: var_z >= 0; dvar_z <= 0 -> dvar_a <= 0, dvar_b <= 0; zero delta -> zero output

## Validation
```
test/stealth/kern/test_moment_gemm.py   ref64 x 5 shapes x 3 ops, monte carlo, invariants
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main --cpu -k moment_gemm      # all pass
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
