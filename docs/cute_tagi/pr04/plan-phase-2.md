# PR04 phase 2: MixtureReLU, MixtureSigmoid, MixtureTanh, EvenExp

design: sec 1 (scope), 9 (monte carlo) · depends: pr04.1 · branch: cute/pr04

## Changes from earlier PRs
none

## Objective
the closed-form (mixture) activations match legacy and their moments match sampling.

## Scope
in:
- `layers/act`: MixtureReLU, MixtureSigmoid, MixtureTanh, EvenExp (cpu + cuda kernels)
- ref64 for each (closed-form Gaussian moments)
out: anything not on main

## Files
```
stealth/src/
├── kern/cpu/elementwise.cpp         + mixture acts, EvenExp
├── kern/cuda/elementwise.cu         + mixture acts, EvenExp
└── layers/act.cpp                   + MixtureReLU MixtureSigmoid MixtureTanh EvenExp
pytagi/stealth/activation.py         + 4 classes
test/stealth/
├── ref64/act.py                     + 4 acts
└── layers/test_act_mixture.py       NEW
```

## Seams to test at
- Layer interface, Linear -> Act -> Linear pair vs legacy (as phase 1)

## Expected results
- 3-way within D2 for fwd mu, var, jcb and input delta
- monte carlo: 1e6 samples of z ~ N(mu, var) over a grid mu in [-4, 4], var in [1e-4, 4]:
  output mean and var inside 3 sigma of the sample stats
- invariant: var >= 0 on the grid

## Validation
```
test/stealth/layers/test_act_mixture.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k act_mixture
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
