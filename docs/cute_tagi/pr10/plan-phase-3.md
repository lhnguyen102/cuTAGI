# PR10 phase 3: gate GEMM on MomentGemm, V4 time series

design: sec 7b (L-S3, R9), 5.2 · depends: pr10.2 · branch: cute/pr10

## Changes from earlier PRs
- C24: band gate = stealth mean over the 5 seeds inside the legacy min-max band; copies of
  the examples change the forward pass (stealth net(x) returns Moments)

## Objective
the 4 LSTM gates run as one MomentGemm per time step, and both time-series examples reach the
legacy accuracy.

## Scope
in:
- gates = MomentGemm([x_t, h_{t-1}], [W_ih | W_hh]) + bias, one GEMM for 4 gates (cpu + cuda);
  SLSTM gets it through the cpu adapter
- gate OpKey in the tuner (M = batch, N = 4H, K = in + H)
- V4 scripts: copies of examples/time_series_forecasting.py (LSTM) and
  examples/time_series_smoother.py (SLSTM) using pytagi.stealth
out: fused cell kernel, SLSTM on cuda

## Files
```
stealth/
├── src/layers/lstm.cpp            gates via kern::moment_gemm_fwd / bwd_in / bwd_par
├── src/layers/slstm.cpp           same through the cpu adapter
├── src/kern/cpu/lstm.cpp          - gate loops (cell math stays)
├── src/kern/cuda/lstm.cu          - gate kernels (cell math stays)
└── include/stealth/tune/registry.h + lstm gate shapes
test/stealth/
├── layers/test_lstm.py            R1-R3 rerun after the move
└── nets/
    ├── v4_time_series_forecasting.py   NEW
    └── v4_time_series_smoother.py      NEW
docs/cute_tagi/pr10/results.md     R8 gap, R9 table, ms/step before/after
```

## Seams to test at
- Layer interface: R1-R5 unchanged after the move
- Net interface: V4 scripts (user level)

## Expected results
- R1-R5 within D2 after the move
- LSTM step ms/iter (seq_len 5, H = 40, batch 8, cuda) recorded before and after
- R9: stealth 5-seed mean of test MSE and log-likelihood of both examples inside the legacy
  5-seed min-max band (C24)

## Validation
```
test/stealth/layers/test_lstm.py  test/stealth/layers/test_slstm.py
python test/stealth/nets/v4_time_series_forecasting.py --seeds 0-4
python test/stealth/nets/v4_time_series_smoother.py --seeds 0-4
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k lstm,slstm
python test/stealth/nets/v4_time_series_forecasting.py --seeds 0-4
python test/stealth/nets/v4_time_series_smoother.py --seeds 0-4
R9 table in pr10/results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
