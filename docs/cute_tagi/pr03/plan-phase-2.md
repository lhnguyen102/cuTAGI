# PR03 phase 2: Update step + state_dict, V1 params after step

design: sec 5.9, 5.5 (D12 keys), 9 (T2, T3) · depends: pr03.1 · branch: cute/pr03

## Changes from earlier PRs
- C10: Param = {name, value, delta}: step takes a Param, there is no ParamDeltas

## Objective
`net.step()` updates Linear params as legacy does, and params save/load with PyTorch keys.

## Scope
in:
- `update.h`: step(Ctx, Param, Cfg, is_readout): mu += dmu, var += dvar with
  cap_factor, var_decay(tau, min_gain) skipping the readout (legacy sequential.cpp)
- Net.step, net.set_cap_factor, net.set_var_decay(tau, min_gain)
- state_dict / load_state_dict: keys `<path>.weight.mu`, `.weight.var`, `.bias.mu`, `.bias.var`
- legacy_map.py: legacy state_dict -> stealth state_dict (T3)
out: TF32 setter (pr12.2)

## Files
```
stealth/
├── include/stealth/update.h         NEW
├── src/update.cpp                   NEW  cpu + cuda step
├── src/net.cpp                      + step, state_dict, setters
└── bindings/net.cpp                 + step, set_cap_factor, set_var_decay, state_dict
pytagi/stealth/sequential.py         + step, state_dict, load_state_dict, setters
test/stealth/
├── legacy_map.py                    + state_dict mapping (T3)
├── layers/test_linear.py            + step cases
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
python -m test.stealth.main -k "linear or state_dict"
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
