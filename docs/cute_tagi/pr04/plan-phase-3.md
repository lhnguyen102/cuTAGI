# PR04 phase 3: Softmax, Remax, ClosedFormSoftmax

design: sec 1 (scope), 9 (invariants) · depends: pr04.1 · branch: cute/pr04

## Changes from earlier PRs
- C19: legacy Remax takes its relu moments from mixture_relu_mean_var, whose var loses up to
  1.7e-3 relative in float32. stealth Remax reuses clamped_normal (src/kern/act_math.h), so
  its fwd var vs legacy differs by that error carried through the log moments: size the
  legacy gate from it, vs ref64 keep D2

## Changes found here
- C20: backward = expected row Jacobian J = (I - mu_out 1^T) diag(rho) (D24), not legacy's
  diagonal: input delta vs ref64 only, legacy compared on fwd. one layer RowwiseAct(kern::RowAct);
  Saved.output; ClosedFormSoftmax with legacy CUDA's floors; legacy CUDA Softmax var on row 0 only
- C21: CPU row sums in double; row act gate rtol 1e-5 + 1e-6 sqrt(cols); Remax also carries 2 x
  its MixtureReLU's measured error (replaces "vs ref64 keep D2" of C19)

## Objective
the row-wise activations (each output depends on the whole row) match legacy in the forward
pass, and their backward applies the expected row Jacobian (D24).

## Scope
in:
- `kern/{cpu,cuda}/reduce`: row softmax, remax, closed-form softmax, fwd + bwd
- `layers/act`: Softmax, Remax, ClosedFormSoftmax
- ref64 for each, + the row Jacobian (dense, to check the rank-1 form)
out: the attention-internal score softmax (pr09)

## Files
```
stealth/
├── include/stealth/kern/reduce.h    NEW  kern::RowAct, row_act_fwd / row_act_bwd (C20)
├── include/stealth/layer.h          Saved.output (C20)
├── src/kern/row_act_math.h          NEW  formulas of one element, cpu + cuda
├── src/kern/cpu/reduce.cpp          NEW  row softmax, remax, closed-form softmax
├── src/kern/cuda/reduce.cu          NEW  one block per row, block_reduce
├── src/layers/act.cpp               + RowwiseAct
└── bindings/act.cpp                 + RowAct, RowwiseAct
pytagi/stealth/activation.py         + 3 classes
test/stealth/
├── ref64/act.py                     + row-wise acts, row Jacobian
├── tolerance.py                     + row act gates (C21)
├── LEGACY_DIFFS.md                  + diagonal Jacobian, CUDA Softmax max, ClosedFormSoftmax
│                                      floors, Remax precision
├── layers/act_cases.py              PairCase ref64 takes row acts
└── layers/test_act_rowwise.py       NEW
```

## Seams to test at
- Layer interface, Linear -> Act pair vs ref64, rows of length 1, 10, 50267

## Expected results
- fwd mu, var 3-way within the row act gate (C21); input delta vs ref64 within it (C20)
- ref64 rank-1 input delta == J^T dmu, (J^2)^T dvar of the dense J
- invariants (Softmax, Remax; ClosedFormSoftmax rows are not normalized): each row of mu
  sums to 1 within 1e-6; a constant output dmu gives input dmu 0 (1^T J = 0)
- row length 50267 runs on cpu and cuda (readout width)

## Validation
```
test/stealth/layers/test_act_rowwise.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k act_rowwise
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
