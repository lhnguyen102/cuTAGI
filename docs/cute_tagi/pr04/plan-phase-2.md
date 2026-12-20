# PR04 phase 2: MixtureReLU, MixtureSigmoid, MixtureTanh, EvenExp

design: sec 1 (scope), 9 (monte carlo) · depends: pr04.1 · branch: cute/pr04

## Changes from earlier PRs
- C16: fwd of an elementwise act is gated by assert_act_close (jcb atol 1e-6, var atol from it)
- C18: one C++ layer ElementwiseAct(kern::Act); the 4 acts are new kern::Act values. act_at in
  src/kern/act_math.h gives (mu, jcb) and the kernels set var = jcb^2 var: the mixture acts
  need act_at to take var and return it

## Changes found here
- C19: act_at(act, mu, var, index); mixture acts = clamped normal about the clamp point;
  gate assert_act_close(new, ref, var_atol, mu_atol); legacy var compared at legacy
  precision, not on CUDA for MixtureSigmoid, MixtureTanh

## Objective
the closed-form (mixture) activations match legacy and their moments match sampling.

## Scope
in:
- kern::Act MixtureReLU, MixtureSigmoid, MixtureTanh, EvenExp (cpu + cuda via act_math.h);
  Python classes in pytagi.stealth
- ref64 for each (closed-form Gaussian moments)
out: anything not on main

## Files
```
stealth/
├── include/stealth/kern/elementwise.h   + 4 kern::Act values
├── src/kern/act_math.h                  + mixture acts, EvenExp; act_at takes var, index (C19)
└── bindings/act.cpp                     + 4 Act values
pytagi/stealth/activation.py         + 4 classes
test/stealth/
├── ref64/act.py                     + 4 acts
├── tolerance.py                     assert_act_close takes var_atol, mu_atol (C19)
├── LEGACY_DIFFS.md                  + mixture var precision, CUDA mixture var, EvenExp expm1
├── layers/act_cases.py              NEW  act runs shared with test_act_elementwise.py
└── layers/test_act_mixture.py       NEW
```

## Seams to test at
- Layer interface, Linear -> Act -> Linear pair vs legacy (as phase 1)

## Expected results
- 3-way within D2 for fwd mu, var, jcb and input delta; legacy var within legacy float32
  precision (C19)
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
