# PR09 phase 2: S2 buffers -> Saved + workspace

design: sec 7 (37-array table), 5.6 · depends: pr09.1 · branch: cute/pr09

## Changes from earlier PRs
- C25: net.debug_buffer_bytes = bytes of the edge / delta pool only. the memory report also
  needs the Saved buffers each layer reserves (not in the pool); add them to the count

## Objective
attention keeps only what backward needs between passes; everything else lives in the shared
workspace, cutting memory per layer from ~132 MB to ~17 MB at fineweb size.

## Scope
in:
- move each of the 37 legacy arrays to Saved, a view, or fwd/bwd workspace (design sec 7 table)
- q/k/v deltas as views into delta_in_proj (no cat)
- AttentionScores keeps var_qk / var_att only when enabled
out: kernel changes (phase 3)

## Files
```
stealth/src/layers/attention.cpp     buffers -> Saved + workspace
test/stealth/
├── layers/data/attention_s1.npz     NEW  phase 1 outputs (bit-equal check)
├── layers/test_attention.py         + bit-equal vs s1
└── nets/test_attention_memory.py    NEW
```

## Seams to test at
- Layer interface: the phase 1 V1 matrix, unchanged
- Plan memory report (peak bytes)

## Expected results
- phase 1 matrix passes, results bit-equal to phase 1 (same kernels, same order)
- fineweb B=16 T=64 E=768 H=8 rope on: Saved per layer <= 20 MB; L=8 total peak
  <= 300 MB (legacy ~1.06 GB)

## Validation
```
test/stealth/layers/test_attention.py           + bit-equal vs phase 1 outputs (stored .npz)
test/stealth/nets/test_attention_memory.py      peak bytes, L=1 and L=8
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k attention
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
