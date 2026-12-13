# PR11 phase 2: autoencoder V4, input delta between nets

design: sec 9 (V4), 5.8 · depends: pr11.1 · branch: cute/pr11

## Changes from earlier PRs
none

## Objective
the encoder-decoder example trains on stealth with two nets chained as legacy does, and
reaches the legacy reconstruction error.

## Scope
in:
- net.input_delta() -> MomentsDelta at the net input (legacy: input_state_update +
  input_delta_z_buffer); feeds encoder.set_delta_z(...) as in examples/autoencoder.py
- OutputUpdater shim and the legacy buffer properties used by the example
  (output_z_buffer, input_delta_z_buffer) map to these calls
- V4 script: copy of examples/autoencoder.py with pytagi.stealth (MNIST, 2 epochs, batch 20)
out: a one-Module encoder-decoder (works after pr06; not needed for parity)

## Files
```
stealth/src/net.cpp                            + input_delta
stealth/bindings/net.cpp                       + input_delta
pytagi/stealth/
├── sequential.py                              + input_delta, input_state_update,
│                                                input_delta_z_buffer (shim property)
└── output_updater.py                          + buffer-argument path used by autoencoder
test/stealth/nets/
├── test_chained_nets.py                       NEW  decoder input delta -> encoder
└── v4_autoencoder.py                          NEW
docs/cute_tagi/pr11/results.md                 NEW  MSE per epoch, legacy vs stealth
```

## Seams to test at
- Net interface: input_delta between two nets
- user interface: autoencoder script, same seed in both libraries

## Expected results
- chained nets, 1 step: decoder input delta == legacy within D2; encoder params after step rtol 1e-4
- V4: reconstruction MSE after 2 epochs inside the legacy 5-seed min-max band

## Validation
```
test/stealth/nets/test_chained_nets.py
python test/stealth/nets/v4_autoencoder.py --seeds 0-4
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k "convtranspose2d or chained_nets"
python test/stealth/nets/v4_autoencoder.py --seeds 0-4
MSE table in pr11/results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
