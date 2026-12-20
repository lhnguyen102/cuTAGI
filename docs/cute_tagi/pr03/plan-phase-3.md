# PR03 phase 3: V3 one train step of a 3-Linear net

design: sec 9 (V3) · depends: pr03.2 · branch: cute/pr03

## Changes from earlier PRs
- C15: neither net calls set_cap_factor: both clip with the default cap factor (batch 32 -> 2)

## Objective
a full train step (forward, output delta, backward, step) of a multi-layer net matches legacy,
so delta propagation between layers is right before any activation exists.

## Scope
in:
- test net Linear(20,16) -> Linear(16,8) -> Linear(8,4), batch 32, fixed seed, random delta
  (Operands: the default cap clips 33% of the mean deltas)
- same net in legacy pytagi.nn, params copied via legacy_map
out: activations (pr04: V3 on MNIST MLP)

## Files
```
test/stealth/
├── tolerance.py                     + V3_RTOL
├── legacy_map.py                    + legacy Linear params as (mu, var) pairs
├── layers/test_linear.py            uses that helper
└── nets/test_v3_linear.py           NEW
```

## Seams to test at
- Net interface (Python), both libraries in one process

## Expected results
- all params after 1 step: rtol 1e-4 (V3 gate) vs legacy, D2 vs ref64
- 10 steps: no NaN, var > 0 everywhere

## Validation
```
test/stealth/nets/test_v3_linear.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k v3
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
