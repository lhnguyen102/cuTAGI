# PR11 phase 1: ConvTranspose2d = MomentGemm + col2im, V1

design: sec 5.2 (ConvTranspose2d), 5.5 (D12), D23 · depends: pr07 · branch: cute/pr11

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C12: init via param_init.h; the bias delta kernel is kern::moment_gemm_bwd_bias
- C15: ConvTranspose2d returns N from update_batch_size, as Conv2d

## Objective
ConvTranspose2d runs as MomentGemm + col2im with the PyTorch weight layout, reusing the pr07
im2col/col2im kernels, and matches legacy ConvTranspose2d on cpu and cuda.

## Scope
in:
- layers/convtranspose2d: constructor = main's args (in_channels, out_channels, kernel_size, bias,
  stride, padding, padding_type 1 | 2, in_width, in_height, gain_weight, gain_bias, init_method)
- weight [C_in, C_out, kH, kW] (PyTorch), viewed as [C_in, C_out*kH*kW]; bias [C_out]
- dataflow:
  fwd      x(N,C_in,H,W) -view-> X(N*H*W, C_in) -MomentGemm(W)-> cols(N*H*W, C_out*k*k)
           -col2im (sum overlaps: mu + mu, var + var)-> (N, C_out, Ho, Wo) + bias
  bwd_in   dY -im2col-> dcols -MomentGemm bwd_in(W)-> dX
  bwd_par  dW = MomentGemm bwd_par(X, dcols)
- legacy_map.py: legacy ConvTranspose2d weight order -> [C_in, C_out, kH, kW] (T3 decides)
- ref64 from the same equations
out: groups, dilation, output_padding (not on main); implicit GEMM (pr12.2)

## Files
```
stealth/
├── include/stealth/layers/convtranspose2d.h   NEW
├── src/layers/convtranspose2d.cpp             NEW  reuses kern im2col / col2im (pr07)
└── bindings/convtranspose2d.cpp               NEW
pytagi/stealth/convtranspose2d.py              NEW
test/stealth/
├── legacy_map.py                              + ConvTranspose2d
├── ref64/convtranspose2d.py                   NEW
└── layers/test_convtranspose2d.py             NEW
```

## Seams to test at
- Layer interface: ConvTranspose2d -> ReLU pair vs legacy, params copied via legacy_map
- torch nn.ConvTranspose2d with var = 0 (T1)

## Expected results
- 3-way (stealth, legacy, ref64) within D2: fwd mu, var; input delta; dparam; params after step
- cases from examples/autoencoder.py: (32->32, k3, s2, padding_type 2, 7x7 -> 14x14),
  (32->16, k3, s2, 14x14 -> 28x28), (16->1, k3, p1); plus (3->8, k4, s1) and batch 1, 20
- T1: var_w = var_x = 0 -> output == torch conv_transpose2d rtol 1e-6
- T3: legacy -> stealth weights bit-equal after legacy_map
- run twice bit-equal (col2im without atomics)

## Validation
```
test/stealth/layers/test_convtranspose2d.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k convtranspose2d
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
