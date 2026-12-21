# PR10 phase 2: SLSTM + SLinear + Plan.smoother

design: sec 7b (L3, L4, L6), 5.6, D22 · depends: pr10.1 · branch: cute/pr10

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C15: SLSTM and SLinear return the batch B from update_batch_size, as LSTM

## Objective
the smoothing LSTM model trains and smooths in stealth on cpu with the same smoothed series as
legacy, and no layer reads another layer's private state.

## Scope
in:
- layers/slstm (LSTM + per-step history over num_samples, RTS smoother over the history)
- layers/slinear (Linear + per-step history; smoother from smoothed_in[0])
- Plan.smoother(): nodes in forward order; each node gets the smoothed Moments of its inputs;
  error naming the node if a node in the chain has no smoother (L3)
- net.smoother() -> (mu, var) of the readout; net.get_outputs_smoother()
- SLSTM cpu only (as main); cuda net with SLSTM -> clear error
out: SLSTM on cuda; MomentGemm gates (phase 3)

## Files
```
stealth/
├── include/stealth/
│   ├── plan.h                     + smoother()
│   ├── layers/slstm.h             NEW
│   └── layers/slinear.h           NEW
├── src/
│   ├── plan.cpp                   + smoother pass
│   ├── layers/slstm.cpp           NEW
│   ├── layers/slinear.cpp         NEW
│   └── kern/cpu/slstm.cpp         NEW  copied legacy smoother loops
└── bindings/slstm.cpp             NEW
pytagi/stealth/
├── slstm.py  slinear.py           NEW
└── sequential.py                  + smoother, get_outputs_smoother
test/stealth/
├── legacy_map.py                  + SLSTM, SLinear
├── layers/test_slstm.py           NEW  R4, R5
└── nets/test_lstm_legacy_suite.py NEW  R10: port of test/py_unit/test_lstm.py (9 tests)
```

## Seams to test at
- Layer interface: SLSTM, SLinear vs legacy (cpu)
- Net interface: smoother(), get_outputs_smoother(), get_lstm_states(time_step) for SLSTM

## Expected results
- R4: SLSTM(in,40) -> SLSTM(40,40) -> SLinear(40,1) over a 50-step series: fwd, bwd, step D2
- R5: net.smoother() mu, var per step and smoothed lstm states within D2 of legacy
- a net with a Linear between SLSTM and SLinear -> error message names that node
- R10: the 9 legacy LSTM tests pass on stealth (cpu; cuda tests for LSTM only)

## Validation
```
test/stealth/layers/test_slstm.py
test/stealth/nets/test_lstm_legacy_suite.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k lstm,slstm
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
