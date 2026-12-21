# PR10 phase 1: LSTM as one layer, layer-owned state

design: sec 7b (L1, L2, L5), 5.5, D22 · depends: pr06 · branch: cute/pr10

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C12: init via param_init.h (fan_in = input_size + output_size); to be bit-equal to legacy for
  the same seed, draw the gates in legacy order f,i,c,o
- C15: LSTM returns the batch B from update_batch_size (legacy: block_size), not B*T

## Objective
LSTM runs in stealth on cpu and cuda as one graph node, carries h and c across net(x) calls,
and matches legacy LSTM. no kernel math changes yet.

## Scope
in:
- legacy lstm loops (src/lstm_layer.cpp, src/lstm_layer_cuda.cu) copied into kern/{cpu,cuda}/lstm
- layers/lstm: constructor = main's args (input_size, output_size, last_timestep, seq_len, bias,
  gain_weight, gain_bias, init_method); time loop inside the node
- backward without the previous layer's jcb (L1)
- layer-owned h, c prior: reset_state, get_state(time_step), set_state (L2)
- net.reset_lstm_states, get_lstm_states(time_step=-1), set_lstm_states (keys = node paths)
- params: weight_ih [4H,in], weight_hh [4H,H] as column views of one [4H, in+H] buffer, bias [4H];
  gates i,f,g,o (L5)
- legacy_map.py: legacy gate blocks f,i,c,o of [H, in+H] -> stealth layout
out: SLSTM, SLinear, smoother (phase 2); MomentGemm gates (phase 3)

## Files
```
stealth/
├── include/stealth/
│   ├── layer.h                    + reset_state, get_state, set_state, smoother hooks
│   ├── layers/lstm.h              NEW
│   └── kern/lstm.h                NEW  cell fwd/bwd entry points (cpu, cuda)
├── src/
│   ├── layers/lstm.cpp            NEW
│   ├── kern/cpu/lstm.cpp          NEW  copied legacy loops
│   └── kern/cuda/lstm.cu          NEW  copied legacy kernels
└── bindings/lstm.cpp              NEW
pytagi/stealth/
├── lstm.py                        NEW  LSTM class
└── sequential.py                  + reset_lstm_states, get/set_lstm_states
test/stealth/
├── legacy_map.py                  + LSTM gate reorder + x|h split
└── layers/test_lstm.py            NEW  R1, R2, R3, R6, R7, R8
```

## Seams to test at
- Layer interface: LSTM node vs legacy pytagi.nn.LSTM, params copied via legacy_map
- Net interface: state calls (reset / get / set)
- torch nn.LSTM with var = 0 (T1)

## Expected results
- R1: fwd mu/var, input delta, params after step within D2; seq_len 1 and 5,
  last_timestep on/off, batch 1 and 8, cpu and cuda
- R2: 3 consecutive net(x) calls == legacy; reset_state then net(x) == a fresh net
- R3: get_state -> set_state -> net(x) bit-equal to no round trip; time_step -1 and 0..T-1
- R6: var = 0, bias_hh = 0 -> output == torch nn.LSTM rtol 1e-6
- R7: legacy params -> stealth -> legacy bit-equal
- R8 (informative): monte carlo of one cell step, gap recorded in pr10/results.md

## Validation
```
test/stealth/layers/test_lstm.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k lstm
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
