# PR08 phase 1: LayerNorm, RMSNorm (full Jacobian), V1

design: sec 1, D13, D19 · depends: pr06 · branch: cute/pr08

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C21: reduce.cu has block_reduce (fixed order, one block per row) and reduce.cpp sums rows in
  double: reuse them for the row mean/var

## Objective
the transformer norms work; RMSNorm uses the full Jacobian only, checked against float64.

## Scope
in:
- `layers/layernorm` (eps, weight, bias), `layers/rmsnorm` (eps, weight; full-Jacobian backward)
- `kern/{cpu,cuda}/reduce`: row mean/var reductions, fixed order
- LEGACY_DIFFS.md row: "RMSNorm: legacy main uses diagonal Jacobian; stealth full (D19)"
out: options from design sec 11 (1+w, no weight)

## Files
```
stealth/
├── include/stealth/layers/layernorm.h  rmsnorm.h   NEW
├── src/kern/cpu/reduce.cpp          + row norms
├── src/kern/cuda/reduce.cu          + row norms
├── src/layers/layernorm.cpp  rmsnorm.cpp           NEW
└── bindings/norms.cpp               NEW
pytagi/stealth/
├── layer_norm.py                    NEW
└── rms_norm.py                      NEW
test/stealth/
├── LEGACY_DIFFS.md                  + RMSNorm row (D19)
├── ref64/norms.py                   NEW
└── layers/test_norms.py             NEW
```

## Seams to test at
- Layer interface; LayerNorm vs legacy + ref64; RMSNorm vs ref64 only
- torch nn.LayerNorm / nn.RMSNorm with var = 0 (T1)

## Expected results
- LayerNorm: 3-way within D2 (fwd, input delta, dparam), rows E = 8, 768, batch 1 and 64
- RMSNorm: stealth == ref64 within D2; legacy differs (logged in ledger)
- T1: rtol 1e-6 vs torch with var = 0

## Validation
```
test/stealth/layers/test_norms.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k norms
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
