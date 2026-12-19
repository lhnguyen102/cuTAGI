# PR03 phase 1: Layer + Linear + chain Net + Python, V1 Linear

design: sec 2, 5.5, 5.8, D12, D21 · depends: pr02 · branch: cute/pr03

## Changes from earlier PRs
- C6: kern:: has no Stream argument yet. add it to moment_gemm.h and provider.h with Ctx
- C7: Workspace exists (stealth/workspace.h); Ctx.ws refers to it. Linear gets its Cfg from
  tune::pick_moment_gemm_* (CUDA only), then passes Cfg + Workspace to kern::. Stream must also
  reach cublas_ref.cu (cublasSetStream) and tune/moment_gemm.cpp (timed runs)

## Objective
a user builds `pytagi.stealth.Sequential(Linear(...))`, runs forward and backward from a given
output delta, and gets the same mu, var and deltas as legacy Linear.

## Scope
in:
- `layer.h`: Layer (out_shape, forward, backward, param_delta, params, set_option,
  diagnostics), Ctx, Saved, Params; Stream argument on kern::moment_gemm_* (C6)
- `layers/linear`: forward = moment_gemm_fwd + bias; backward = bwd_in; param_delta = bwd_par;
  weight [out, in], bias [out] (D12)
- `net.h` Net as a plain chain (layers in order; no Tracer, no fan-out yet):
  forward, set_delta_z (raw output delta), backward
- Python: `pytagi.stealth.{Sequential, Linear, Moments}`; `net(mu_x, var_x=None) -> Moments`;
  m.mu / m.var as numpy (DLPack later)
- `test/stealth/legacy_map.py`: copy legacy Linear params -> stealth ([out,in], no change)
- `test/stealth/ref64/linear.py`
out: step / update (phase 2), activations (pr04), observe (pr05)

## Files
```
stealth/
├── include/stealth/
│   ├── layer.h                      NEW  Layer, Ctx, Saved, Params
│   ├── net.h                        NEW  chain Net
│   ├── kern/{moment_gemm,provider}.h  + Stream
│   └── layers/linear.h              NEW
├── src/
│   ├── net.cpp                      NEW
│   ├── kern/cuda/moment_gemm.cu     + Stream
│   └── layers/linear.cpp            NEW
└── bindings/net.cpp  linear.cpp     NEW
pytagi/stealth/
├── __init__.py                      + exports
├── moments.py                       NEW
├── sequential.py                    NEW
└── linear.py                        NEW
test/stealth/
├── legacy_map.py                    NEW  Linear
├── ref64/linear.py                  NEW
└── layers/test_linear.py            NEW
```

## Seams to test at
- Layer interface: Linear through `Sequential` (Python) on cpu and cuda
- legacy: `pytagi.nn.Sequential(Linear)`, same params, `set_delta_z`, `input_delta_z_buffer`
  with `input_state_update = True`

## Expected results
- 3-way (stealth, legacy, ref64) within D2 on Linear(784,100), (100,10), (7,3), batch 1 and 64:
  fwd mu, var; input delta dmu, dvar; dparam (dmu_w, dvar_w, dmu_b, dvar_b)
- cpu == cuda within D2

## Validation
```
test/stealth/layers/test_linear.py    4 shapes x 2 batches x {fwd, din, dparam} x {cpu, cuda}
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k linear
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
