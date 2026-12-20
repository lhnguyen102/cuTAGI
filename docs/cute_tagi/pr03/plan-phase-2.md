# PR03 phase 2: Update step + state_dict, V1 params after step

design: sec 5.9, 5.5 (D12 keys), 9 (T2, T3) · depends: pr03.1 · branch: cute/pr03

## Changes from earlier PRs
- C10: Param = {name, value, delta}: step takes a Param, there is no ParamDeltas
- C14, C15 (found here): update interface without Cfg; default cap factor = legacy batch rule

## Objective
`net.step()` updates Linear params as legacy does, and params save/load with PyTorch keys.

## Scope
in:
- `update.h`: step(Ctx, Param, cap_factor, var_factor): mu += dmu, var += dvar with
  cap_factor, var_decay(tau, min_gain) skipping the readout and biases (legacy sequential.cpp, C14)
- default cap factor = legacy batch rule (C15)
- Net.step, net.set_cap_factor, net.set_var_decay(tau, min_gain)
- state_dict / load_state_dict: keys `<path>.weight.mu`, `.weight.var`, `.bias.mu`, `.bias.var`
- legacy_map.py: legacy state_dict -> stealth state_dict (T3)
out: TF32 setter (pr12.2)

## Files
```
stealth/
├── include/stealth/
│   ├── update.h                     NEW  default_cap_factor, VarDecay, step (C14)
│   ├── kern/update.h                NEW  update_param (cpu, cuda)
│   ├── kern/provider.h              + update_param
│   └── net.h                        + step, setters, StateDict
├── src/
│   ├── update.cpp                   NEW
│   ├── kern/cpu/update.cpp          NEW
│   ├── kern/cuda/update.cu          NEW
│   └── net.cpp                      + step, state_dict, setters
└── bindings/net.cpp                 + step, set_cap_factor, set_var_decay, state_dict
pytagi/stealth/sequential.py         + step, state_dict, load_state_dict, setters
test/stealth/
├── tolerance.py  operands.py        + gate of params after a step
├── ref64/update.py                  NEW
├── legacy_map.py                    + state_dict mapping (T3)
├── layers/test_linear.py            + step cases
├── nets/test_sequential.py          + var decay schedule, step call order
└── nets/test_state_dict.py          NEW  T2, T3
```

## Seams to test at
- Net interface (Python): forward -> set_delta_z -> backward -> step -> state_dict
- legacy Sequential same sequence

## Expected results
- params after 1 step: 3-way within D2, with cap_factor on/off, var_decay tau 0 and 1000
- var_decay leaves the last Linear unchanged
- T2: torch nn.Linear state_dict -> stealth (mu = weight, var = 0) -> keys + bytes bit-equal
- T3: legacy -> stealth values bit-equal

## Validation
```
test/stealth/layers/test_linear.py       + step cases
test/stealth/nets/test_state_dict.py     T2, T3
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k linear -k state_dict
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
