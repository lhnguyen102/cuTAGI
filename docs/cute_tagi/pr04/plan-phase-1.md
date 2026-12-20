# PR04 phase 1: ReLU, LeakyReLU, Sigmoid, Tanh, Softplus; V3 MNIST MLP

design: sec 2 (own Jacobian), 1 (scope) · depends: pr03 · branch: cute/pr04

## Changes from earlier PRs
- C11: Saved holds a view of the input, no copy. add jcb to Saved as memory it owns

## Changes found here
- C16: act fwd gate assert_act_close (jcb atol 1e-6, var atol from it)
- C17: V3 params gate assert_v3_param_close (rtol 1e-4 of before and of the delta)
- C18: one C++ layer ElementwiseAct(kern::Act), formulas in src/kern/act_math.h

## Objective
the 5 elementwise activations work under the new rule (each layer applies its own jcb), and a
real MNIST MLP train step matches legacy.

## Scope
in:
- `kern/{cpu,cuda}/elementwise`: act forward (mu, var, jcb saved), act backward (dmu * jcb,
  dvar * jcb^2)
- `layers/act`: ReLU, LeakyReLU, Sigmoid, Tanh, Softplus; Python classes in pytagi.stealth
- ref64 for each act
out: fusion into the GEMM epilogue (pr12.1), mixture acts (phase 2), row-wise acts (phase 3)

## Files
```
stealth/
├── include/stealth/
│   ├── kern/elementwise.h           NEW  kern::Act, act_fwd, act_bwd
│   ├── kern/provider.h              + act_fwd, act_bwd
│   ├── buffer.h                     + Buffer::reserve
│   ├── layer.h                      + Saved.jcb
│   └── layers/act.h                 NEW  ElementwiseAct (C18)
├── src/
│   ├── kern/act_math.h              NEW  formulas shared by cpu and cuda
│   ├── kern/cpu/elementwise.cpp     NEW
│   ├── kern/cuda/elementwise.cu     NEW
│   └── layers/act.cpp               NEW
└── bindings/act.cpp                 NEW
pytagi/stealth/activation.py         NEW  ReLU LeakyReLU Sigmoid Tanh Softplus
test/stealth/
├── tolerance.py                     + assert_act_close (C16), assert_v3_param_close (C17)
├── LEGACY_DIFFS.md                  + CPU LeakyReLU, Softplus binding and precision
├── ref64/act.py                     NEW
├── layers/test_act_elementwise.py   NEW
├── nets/test_v3_linear.py           uses assert_v3_param_close
└── nets/test_v3_mnist_mlp.py        NEW
```

## Seams to test at
- Layer interface, as a pair: stealth Linear -> Act -> Linear vs legacy same stack
  (legacy multiplies jcb inside the next Linear; the pair hides that difference)

## Expected results
- per act: fwd mu, var, jcb and input delta of the first Linear, 3-way within D2
- V3: MNIST MLP 784-100(ReLU)-100(ReLU)-10, batch 64, 1 step from a fixed output delta:
  all params rtol 1e-4 vs legacy

## Validation
```
test/stealth/layers/test_act_elementwise.py   5 acts x {fwd, din} x {cpu, cuda}
test/stealth/nets/test_v3_mnist_mlp.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k act_elementwise -k v3
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
