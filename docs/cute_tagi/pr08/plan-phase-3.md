# PR08 phase 3: sparse readout mode, bit-equal to dense

design: sec 3, 5.3, D20, ADR 0001 · depends: pr08.2 · branch: cute/pr08

## Changes from earlier PRs
- C23: Hrc (pr05.2) accepts only the dense output, labels.shape + (num_units,); this phase adds
  the sparse output. model.indices(y) gives (tokens, num_levels) 1-based ids
- C7: no_split_k is a field of OpKey; tune::pick_moment_gemm_* do not set it yet. add the argument
- C25, C27: PlanKey (plan.h) = {inputs, train, keep_edges}; add the sparse bit and the OutputIndices argument
  of Plan::forward
- C26: a net may have several outputs and several readouts (nodes with params that feed no
  other one). set_output_indices must name the readout it applies to, or raise on a net with
  more than one output
- C8: no_split_k also excludes cuBLAS. dense readout (1024, 50267, 768), fwd + bwd_in + bwd_par:
  35.4 ms vs 21.4 ms cuBLAS (pr02/results.md). record dense ms vs legacy; a net
  that never sets output indices does not need the fixed order

## Objective
the readout computes, ships and updates only the path units, giving the same posterior as the
dense path, bit for bit.

## Scope
in:
- Linear sparse mode: gather rows of W for the path units; sorted (token, unit) reduction for
  the param delta; step touches only touched rows
- net.set_output_indices(idx, n_obs): consumed by the next forward; PlanKey sparse = yes
- readout OpKey with no_split_k (D20)
- port of test/py_unit/test_sparse_readout.py cases
- Hrc observes the sparse output (tokens, num_levels) too: the delta at (token, level) is
  gaussian at hrc_obs_at, no scatter (C23)
out: hrc ids and dense observe (done in pr05.2)

## Files
```
stealth/
├── src/layers/linear.cpp            + sparse mode
├── src/kern/cuda/sparse_readout.cu  NEW  row gather, sorted (token, unit) reduce
├── src/kern/cpu/sparse_readout.cpp  NEW
├── src/plan.cpp                     + PlanKey sparse
├── src/observation.cpp              + Hrc on the sparse output (C23)
└── src/net.cpp                      + set_output_indices
pytagi/stealth/sequential.py         + set_output_indices
test/stealth/nets/test_sparse_readout.py   NEW
```

## Seams to test at
- Net interface (Python): sparse vs dense net, same params, hrc observation

## Expected results
- sparse readout outputs == dense outputs at path units, bit-equal
- params after 1 step: sparse == dense, bit-equal (touched rows); untouched rows unchanged
- a forward without fresh indices runs dense (indices consumed)
- readout width 50267, B*T = 1024: sparse readout fwd+bwd+step ms recorded vs dense

## Validation
```
test/stealth/nets/test_sparse_readout.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k sparse_readout
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
