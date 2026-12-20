# PR13 phase 1: pytagi.nn re-exports stealth

design: sec 10 (cutover 1), D9 · depends: pr10, pr11, pr12 · branch: cute/pr13

## Changes from earlier PRs
- C12: pytagi.manual_seed must also seed stealth (cutagi_stealth.manual_seed)
- C13: layer.bias is Moments | None in stealth, a bool in legacy; Moments does not unpack as
  `mu, var = net(x)`
- C14: legacy save()/load() keep the var decay step count; a shim for them must keep
  VarDecay.num_steps, which state_dict does not carry
- C24: legacy scripts pass flat x to net(x) and read flat (mu, var) back; stealth takes
  (rows, in) and returns Moments. Sequential has device, output_shape and the buffer
  properties (pr05.3, handles from pr11.2); train() / eval() are still missing

## Objective
existing user code `from pytagi.nn import ...` runs on stealth for every ported layer, and the
legacy test suite passes against it; nothing is deleted yet.

## Scope
in:
- pytagi/nn/__init__.py: ported names (incl. LSTM, SLSTM, SLinear, ConvTranspose2d) from
  pytagi.stealth; DDP still from legacy
- `PYTAGI_LEGACY=1` env switch back to the full legacy imports (rollback within this phase)
- fixes to shims where a legacy test uses an API stealth lacks (each listed in pr13/results.md)
out: deleting legacy (phase 2)

## Files
```
pytagi/nn/__init__.py                ported names -> pytagi.stealth; PYTAGI_LEGACY switch
pytagi/stealth/*.py                  shim fixes found by the legacy suite
test/stealth/smoke_examples.sh       NEW
docs/cute_tagi/pr13/results.md       NEW  shim fixes, V4 reruns
```

## Seams to test at
- user interface: legacy test suite + examples, unchanged files

## Expected results
- `python -m test.py_unit.main`: same pass count as base, now on stealth
- examples smoke run (1 iter each): mnist_bench, resnet18_cifar10, regression,
  regression_heteros, fineweb_gpt2, time_series_forecasting, time_series_smoother, autoencoder -> no error
- V4 rerun through pytagi.nn: MNIST +-0.2%, CIFAR +-0.3%, fineweb L4 CE +-0.02

## Validation
```
python -m test.py_unit.main
bash test/stealth/smoke_examples.sh
PYTAGI_LEGACY=1 python -m test.py_unit.main      # rollback path still works
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main
python -m test.py_unit.main && ./build/run_tests
bash test/stealth/smoke_examples.sh
V4 results in pr13/results.md
```
