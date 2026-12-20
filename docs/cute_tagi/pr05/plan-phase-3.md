# PR05 phase 3: OutputUpdater shim, MNIST V4, O8

design: sec 5.7, 5.8 (shims), 9 (V4) · depends: pr05.2 · branch: cute/pr05

## Changes from earlier PRs
C22: observe takes y and var_obs in the shape of the output; legacy scripts pass them flat, so
the shim reshapes them to the output shape (update_heteros: last dimension halved)
C23: Hrc takes labels, legacy update_using_indices takes ids + obs from label_to_obs: the shim
observes gaussian(var_obs) on a dense y that is NaN off the path (NaN -> delta 0), equal to hrc
found here: C24 (copies adapt net(x); Sequential device, output_shape, buffer properties;
5-seed band gate on the stealth mean; test/stealth/main.py on fire, --slow, -k a,b)

## Objective
an old training script runs on stealth with the import and the forward pass changed (C24),
and reaches the legacy accuracy and regression curves.

## Scope
in:
- `pytagi.stealth.OutputUpdater` shim: update, update_heteros, update_using_indices call
  observe; accepts the legacy output_states / delta_states arguments
- copies of examples/mnist_bench.py, regression.py, regression_heteros.py under
  test/stealth/nets/, one loop for both libraries; they change the forward pass (C24)
- Sequential: device, output_shape, output_z_buffer / input_delta_z_buffer (the net) (C24)
out: CIFAR, fineweb (later PRs)

## Files
```
pytagi/stealth/output_updater.py     NEW  shim -> observe
pytagi/stealth/sequential.py         + device, output_shape, output_z_buffer, input_delta_z_buffer
test/stealth/
├── main.py                          fire; + --slow (C24)
├── devices.py                       + slow
├── layers/test_output_updater.py    NEW  shim deltas vs legacy OutputUpdater
└── nets/
    ├── test_v4_mnist.py             NEW  (slow)
    └── test_o8_regression.py        NEW
docs/cute_tagi/pr05/results.md       + acc, RMSE, LL (O3 time from phase 2)
```

## Seams to test at
- Python user interface (scripts), same seed in both libraries

## Expected results
- V4 MNIST FNN 3 epochs: test accuracy within +-0.2% of legacy
- O8 regression and regression_heteros: stealth mean of test log-likelihood and RMSE over
  5 seeds inside the legacy 5-seed min-max band (C24)

## Validation
```
test/stealth/layers/test_output_updater.py
test/stealth/nets/test_v4_mnist.py         (marked slow, runs with --slow; desktop GPU)
test/stealth/nets/test_o8_regression.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k v4_mnist,o8,output_updater --slow
results (acc, RMSE, LL; legacy vs stealth) added to pr05/results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
