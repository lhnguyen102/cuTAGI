# PR07 phase 2: BatchNorm2d, AvgPool2d, MaxPool2d, V1

design: sec 1 (scope), 5.5 · depends: pr07.1 · branch: cute/pr07

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C10: BatchNorm2d is the first layer that differs in train and eval: add Ctx.train here
- C25: net.train() / net.eval() and PlanKey.train exist (pr06.1); an eval plan is forward only.
  set Ctx.train from PlanKey.train. BN keeps its batch stats in Saved; if they point to an edge,
  override Layer::saves_input / saves_output
- C15: BatchNorm2d and the pools return N from update_batch_size (pools have no params)
- C21: reduce.cu has block_reduce (fixed order, one block per row) and reduce.cpp sums rows in
  double: reuse them for the BN batch stats

## Objective
the remaining ResNet layers match legacy in train and eval mode.

## Scope
in:
- `kern/{cpu,cuda}/reduce`: BN batch stats (fixed reduction order), pools
- `layers/batchnorm` (train: batch stats + running stats update; eval: running stats),
  `layers/pool` AvgPool2d, MaxPool2d
- params/buffers: weight, bias, running_mean, running_var (PyTorch names)
out: fusion of BN + act (pr12.1)

## Files
```
stealth/
├── include/stealth/layers/batchnorm.h  pool.h   NEW
├── src/kern/cpu/reduce.cpp          + BN stats, pools
├── src/kern/cuda/reduce.cu          + BN stats, pools
├── src/layers/batchnorm.cpp  pool.cpp           NEW
└── bindings/batchnorm.cpp  pool.cpp             NEW
pytagi/stealth/
├── batch_norm.py                    NEW
└── pooling.py                       NEW  AvgPool2d, MaxPool2d
test/stealth/
├── ref64/batchnorm.py  pool.py      NEW
└── layers/test_batchnorm.py  test_pool.py      NEW
```

## Seams to test at
- Layer interface, Conv2d -> BN -> ReLU and Conv2d -> Pool stacks vs legacy
- train and eval plans differ in BN output (PlanKey.train since pr06.1)

## Expected results
- 3-way within D2: fwd, input delta, dparam, running stats after 1 step, train and eval
- invariant: batch of 2 != 2 batches of 1 for BN (expected), == for pools
- run twice bit-equal

## Validation
```
test/stealth/layers/test_batchnorm.py
test/stealth/layers/test_pool.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k batchnorm,pool
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
