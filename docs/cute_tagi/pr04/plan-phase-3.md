# PR04 phase 3: Softmax, Remax, ClosedFormSoftmax

design: sec 1 (scope), 9 (invariants) · depends: pr04.1 · branch: cute/pr04

## Changes from earlier PRs
- C19: legacy Remax takes its relu moments from mixture_relu_mean_var, whose var loses up to
  1.7e-3 relative in float32. stealth Remax reuses clamped_normal (src/kern/act_math.h), so
  its fwd var vs legacy differs by that error carried through the log moments: size the
  legacy gate from it, vs ref64 keep D2

## Objective
the row-wise activations (each output depends on the whole row) match legacy, including their
backward through the row Jacobian.

## Scope
in:
- `kern/{cpu,cuda}/reduce`: row softmax, remax, closed-form softmax, fwd + bwd
- `layers/act`: Softmax, Remax, ClosedFormSoftmax
- ref64 for each
out: the attention-internal score softmax (pr09)

## Files
```
stealth/
├── include/stealth/kern/reduce.h    NEW
├── src/kern/cpu/reduce.cpp          NEW  row softmax, remax, closed-form softmax
├── src/kern/cuda/reduce.cu          NEW
└── src/layers/act.cpp               + Softmax Remax ClosedFormSoftmax
pytagi/stealth/activation.py         + 3 classes
test/stealth/
├── ref64/act.py                     + row-wise acts
└── layers/test_act_rowwise.py       NEW
```

## Seams to test at
- Layer interface, Linear -> Act pair vs legacy, rows of length 1, 10, 50267

## Expected results
- 3-way within D2 for fwd mu, var and input delta
- invariant: each row of Remax and Softmax mu sums to 1 within 1e-6
- row length 50267 runs on cuda (readout width)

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
