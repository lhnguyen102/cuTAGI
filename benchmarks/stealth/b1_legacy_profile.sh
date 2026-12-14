#!/bin/bash
# B1 legacy profile (docs/cute_tagi/pr01/plan-phase-3.md): ms/iter from a plain
# run, kernel breakdown and GPU busy time from an nsys run, per workload.
# Run from the repository root with the build on the path; writes out/b1/.
set -euo pipefail

OUT_DIR="out/b1"
# Back-to-back ResNet-18 runs on a hot GPU measured 4% slower; idle first.
COOL_DOWN_S=30
mkdir -p "$OUT_DIR"

for model in resnet18 mlp; do
    sleep "$COOL_DOWN_S"
    python -m benchmarks.stealth.b1_legacy_step \
        --model "$model" --out_path "$OUT_DIR/${model}_timing.json"
    sleep "$COOL_DOWN_S"
    nsys profile --force-overwrite=true --trace=cuda \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --export=sqlite --output="$OUT_DIR/$model" \
        python -m benchmarks.stealth.b1_legacy_step \
        --model "$model" --out_path "$OUT_DIR/${model}_nsys_timing.json"
done
