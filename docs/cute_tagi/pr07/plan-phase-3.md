# PR07 phase 3: V2 ResNet block, CIFAR ResNet-18 V4

design: sec 9 (V2, V4), 5.8 (Block example) · depends: pr07.2 · branch: cute/pr07

## Changes from earlier PRs
- C17: params after a step use assert_v3_param_close: rtol 1e-4 of before and of the delta

## Objective
ResNet-18 written as a stealth Module trains on CIFAR-10 to the legacy accuracy, without any
ResNet wrapper in the engine.

## Scope
in:
- `test/stealth/nets/resnet18.py`: Block as in design sec 5.8 (proj Conv2d when stride > 1)
- V2 block test vs legacy ResNetBlock (examples/tagi_resnet_model.py)
- V4 script: copy of examples/resnet18_cifar10.py using the stealth model
out: speed (pr12)

## Files
```
test/stealth/
├── nets/resnet18.py                 NEW  stealth Module ResNet-18
├── blocks/test_v2_resnet_block.py   NEW
├── nets/test_v3_resnet18.py         NEW
└── nets/v4_cifar_resnet18.py        NEW  run script
docs/cute_tagi/pr07/results.md       NEW  CIFAR accuracy
```

## Seams to test at
- Net interface (Python), legacy model with params copied via legacy_map

## Expected results
- V2: 1 block, 1 step: output, input delta, params rtol 1e-4 (C17)
- V3: full ResNet-18, 1 step: all params rtol 1e-4 (C17)
- V4: CIFAR-10 10 epochs, same seed: test accuracy within +-0.3% of legacy

## Validation
```
test/stealth/blocks/test_v2_resnet_block.py
test/stealth/nets/test_v3_resnet18.py
test/stealth/nets/v4_cifar_resnet18.py        (run script, not unittest; desktop GPU)
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k "v2_resnet or v3_resnet18"
python test/stealth/nets/v4_cifar_resnet18.py --epochs 10 --seed 0     # stealth
python examples/resnet18_cifar10.py  (same seed, legacy)                # if no stored baseline
accuracies added to pr07/results.md
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
