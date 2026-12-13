# PR09 phase 3: S3 stages on MomentGemm, fineweb L4 V4

design: sec 7 (S3, S4), 5.2 (per-head view) · depends: pr09.2 · branch: cute/pr09

## Changes from earlier PRs
none

## Objective
in_proj, Q·K^T and S·V run on the shared MomentGemm, and a 4-layer fineweb model trains to the
legacy cross-entropy.

## Scope
in:
- per-head strided MomentsView (no copies) for Q·K^T and S·V
- move in_proj, then Q·K^T, then S·V, then out_proj to MomentGemm: one commit each, V1 after each
- fineweb model as a stealth Module (copy of examples/fineweb_gpt2.py setup), hrc + sparse readout
out: fused attention kernel, TF32 (pr12.2)

## Files
```
stealth/
├── include/stealth/moments_view.h   + per-head strided view
├── src/layers/attention.cpp         in_proj, QK, SV, out_proj -> MomentGemm
└── src/kern/cuda/attention.cu       - moved stages
test/stealth/nets/v4_fineweb.py      NEW  server run script
docs/cute_tagi/pr09/results.md       NEW  ms per move, fineweb CE
```

## Seams to test at
- Layer interface: phase 1 V1 matrix after each stage move
- Net interface: fineweb run (V4 cross-entropy check)

## Expected results
- V1 matrix within D2 after each move
- ms/iter of the attention node recorded per move (B=16, T=64, E=768, H=8)
- V4 fineweb L=4, 20k iters: validation CE within +-0.02 of legacy at the same depth

## Validation
```
test/stealth/layers/test_attention.py
test/stealth/nets/v4_fineweb.py --layers 4 --iters 20000       (server run, launched by Ha)
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k attention
fineweb L4 run id + CE (legacy vs stealth) in pr09/results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
