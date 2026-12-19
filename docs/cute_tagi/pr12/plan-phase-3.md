# PR12 phase 3: CUDA graph, V5 speed

design: sec 6, 9 (V5) · depends: pr12.2 · branch: cute/pr12

## Changes from earlier PRs
- C4: legacy baselines MNIST MLP 3.49 ms, ResNet-18 223.9 ms (pr01/b1_results.md) come from
  benchmarks/stealth/b1_legacy_step.py; v5_speed.py runs stealth on the same step and inputs
- C8: large GEMMs run on cuBLAS, at legacy speed. graph capture must include the cuBLAS calls

## Objective
a cached Plan replays as one CUDA graph, and stealth is at least as fast as legacy on every V5
workload.

## Scope
in:
- Plan captures forward / backward / step into CUDA graphs per PlanKey; replay on later steps
- `TAGI_CUDA_GRAPH=off` switch
- `benchmarks/stealth/v5_speed.py`: legacy vs stealth ms/iter, same model, same batch
out: new kernels; if a workload is slower, the gap goes to a follow-up row in pr12/results.md

## Files
```
stealth/src/plan_graph.cu            NEW  CUDA graph capture / replay per PlanKey
benchmarks/stealth/v5_speed.py       NEW
docs/cute_tagi/pr12/v5_results.md    NEW
```

## Seams to test at
- Net interface: full suite with graphs on and off
- benchmark script (measurement)

## Expected results
- graph on == graph off, bit-equal (fixed Cfg)
- V5, ms/iter, stealth <= legacy:
  MNIST MLP (pr01.3 baseline), ResNet-18 CIFAR B=128 (pr01.3 baseline),
  fineweb L4 (legacy 26.1 ms FP32 / 22.6 ms TF32)

## Validation
```
python -m test.stealth.main && TAGI_CUDA_GRAPH=off python -m test.stealth.main
python benchmarks/stealth/v5_speed.py > docs/cute_tagi/pr12/v5_results.md
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main && TAGI_CUDA_GRAPH=off python -m test.stealth.main
python benchmarks/stealth/v5_speed.py       # every row: stealth <= legacy
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
