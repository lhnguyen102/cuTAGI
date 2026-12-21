# PR07 phase 1: Conv2d (explicit im2col), V1

design: sec 5.2 (Conv2d), 5.5 (D12 layout) · depends: pr06 · branch: cute/pr07

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph(); a MomentGemm forward
  stores its Cfg in Saved.fwd_cfg, as Linear
- C12: init via param_init.h (fan_in = C_in*kH*kW, fan_out = C_out*kH*kW, as legacy); the bias
  delta kernel is kern::moment_gemm_bwd_bias, on the (N*L, C_out) view
- C15: add `Layer::update_batch_size(const Shape& in)` (default: rows of in) and call it from
  Net::step; Conv2d returns N of (N, C, H, W), as legacy. test: params after step vs legacy at
  batch 1 and 16 with the default cap factor

## Objective
Conv2d runs as im2col + MomentGemm with the PyTorch weight layout and matches legacy Conv2d.

## Scope
in:
- `kern/{cpu,cuda}/im2col`: im2col, col2im (deterministic, no atomics); padding_type 1 and 2
- `layers/conv2d`: weight [C_out, C_in, kH, kW] viewed as [C_out, C_in*kH*kW], bias [C_out]
- legacy_map.py: legacy Conv2d weight order -> PyTorch order (T3 decides: none or permute)
out: implicit GEMM (pr12.2), groups/dilation (deferred)

## Files
```
stealth/
├── include/stealth/
│   ├── kern/im2col.h                NEW
│   └── layers/conv2d.h              NEW
├── src/
│   ├── kern/cpu/im2col.cpp          NEW
│   ├── kern/cuda/im2col.cu          NEW
│   └── layers/conv2d.cpp            NEW
└── bindings/conv2d.cpp              NEW
pytagi/stealth/conv2d.py             NEW
test/stealth/
├── legacy_map.py                    + Conv2d
├── ref64/conv2d.py                  NEW
└── layers/test_conv2d.py            NEW
```

## Seams to test at
- Layer interface: Conv2d -> ReLU pair vs legacy
- torch nn.Conv2d with var = 0 (T1)

## Expected results
- 3-way within D2: fwd mu, var; input delta; dparam. cases: (3->64, k3, s1, p1, 32x32),
  (64->128, k3, s2, p1), (64->128, k2, s2, padding_type 2), (1->8, k5, 28x28), batch 1 and 16
- T1: var_w = var_x = 0 -> output == torch conv2d rtol 1e-6
- T3: legacy -> stealth weights bit-equal after legacy_map
- run twice bit-equal

## Validation
```
test/stealth/layers/test_conv2d.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k conv2d
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
