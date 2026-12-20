# PR03 phase 1: Layer + Linear + chain Net + Python, V1 Linear

design: sec 2, 5.5, 5.8, D12, D21 · depends: pr02 · branch: cute/pr03

## Changes from earlier PRs
- C6: kern:: has no Stream argument yet. add it to moment_gemm.h and provider.h with Ctx
- C7: Workspace exists (stealth/workspace.h); Ctx.workspace refers to it. Linear gets its Cfg from
  tune::pick_moment_gemm_* (CUDA only), then passes Cfg + Workspace to kern::. Stream must also
  reach cublas_ref.cu (cublasSetStream) and tune/moment_gemm.cpp (timed runs)

## Objective
a user builds `pytagi.stealth.Sequential(Linear(...))`, runs forward and backward from a given
output delta, and gets the same mu, var and deltas as legacy Linear.

## Scope
in:
- `layer.h`: Layer (out_shape, forward, backward, param_delta, params), Ctx, Saved, Param;
  set_option, diagnostics, Ctx.train wait for their first caller (C10);
  Stream argument on kern::moment_gemm_* (C6)
- `buffer.h`: Buffer, MomentsBuffer = owned host or device memory (C11)
- `param_init`: manual_seed, He / Xavier init, bit-equal to legacy for the same seed (C12)
- `layers/linear`: forward = moment_gemm_fwd + bias; backward = bwd_in; param_delta = bwd_par +
  bwd_bias (C12); weight [out, in], bias [out] (D12); input [..., in], as legacy
- `net.h` Net as a plain chain (layers in order; no Tracer, no fan-out yet):
  forward, set_delta_z (raw output delta), backward, input_delta (C13)
- Python: `pytagi.stealth.{Sequential, Linear, Moments, MomentsDelta}`; `net(mu_x, var_x=None) -> Moments`;
  m.mu / m.var as numpy (DLPack later)
- `test/stealth/legacy_map.py`: copy legacy Linear params -> stealth ([out,in], no change)
- `test/stealth/ref64/linear.py`
out: step / update (phase 2), activations (pr04), observe (pr05)

## Files
```
stealth/
├── include/stealth/
│   ├── buffer.h  stream.h  param_init.h  NEW
│   ├── layer.h                      NEW  Layer, Ctx, Saved, Param
│   ├── net.h                        NEW  chain Net
│   ├── kern/{moment_gemm,provider}.h  + Stream, moment_gemm_bwd_bias
│   ├── tune/{moment_gemm,tuner}.h   + Stream, process_tuner
│   └── layers/linear.h              NEW
├── src/
│   ├── net.cpp  buffer.cpp  param_init.cpp  NEW
│   ├── kern/cpu/moment_gemm.cpp     + moment_gemm_bwd_bias
│   ├── kern/cuda/{moment_gemm,cublas_ref}.cu  + Stream, moment_gemm_bwd_bias
│   └── layers/linear.cpp            NEW
└── bindings/net.cpp  linear.cpp  numpy_arrays.h  NEW
pytagi/stealth/
├── __init__.py                      + exports
├── moments.py                       NEW
├── sequential.py                    NEW
└── linear.py                        NEW
test/stealth/
├── legacy_map.py                    NEW  Linear
├── operands.py                      NEW  inputs + gates shared with kern/test_moment_gemm.py
├── ref64/linear.py                  NEW
├── layers/test_linear.py            NEW
└── nets/test_sequential.py          NEW  chain, batch change, device moves, call order
docs/cute_tagi/pr03/results.md       NEW
```

## Seams to test at
- Layer interface: Linear through `Sequential` (Python) on cpu and cuda
- legacy: `pytagi.nn.Sequential(Linear)`, same params, `set_delta_z`, `input_delta_z_buffer`
  with `input_state_update = True`

## Expected results
- 3-way (stealth, legacy, ref64) within D2 on Linear(784,100), (100,10), (7,3), (129,65), batch 1
  and 64, with and without bias:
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
