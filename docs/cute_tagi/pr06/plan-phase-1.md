# PR06 phase 1: Tracer, Tape, Plan replace the chain

design: sec 3, 5.6, D1, D20 · depends: pr05 · branch: cute/pr06

## Changes from earlier PRs
- C11: Saved points to the input edge, so liveness keeps an edge that a Saved points to until that
  node has run backward (Linear reads mu_a only). edges are MomentsBuffer, owned by Net
- C20: a row act's Saved also points to its output edge (mu_out): liveness keeps that edge
  until the node has run backward too
- C14: Net::step loops the plan nodes; the readout of the var decay = last node with params;
  the cap batch size comes from the node input shape (C15)

## Objective
Net runs from a recorded Tape and a cached Plan instead of a hard-coded chain, with no change in
any result, so graphs (skips, several readouts) become possible.

## Scope
in:
- `tape.h`: Tracer (input, call, output, finish), Tape (nodes: layer, in ids, out id)
- `plan.h`: Plan::build (liveness -> buffer pool, workspace, Saved per node), forward, backward
  (reversed), PlanKey = (input shapes, train/eval, sparse y/n); plan cache in Net
- Sequential traces itself on the first net(x) per PlanKey
out: Module / user forward (phase 2), fusion passes (pr12.1)

## Files
```
stealth/
├── include/stealth/
│   ├── tape.h                       NEW  Tracer, Tape
│   └── plan.h                       NEW  Plan, PlanKey
├── src/
│   ├── tape.cpp                     NEW
│   ├── plan.cpp                     NEW  liveness, buffer pool, workspace
│   └── net.cpp                      chain -> Plan cache
└── bindings/net.cpp                 + debug_plan_builds
pytagi/stealth/sequential.py         traces on first call per PlanKey
test/stealth/nets/test_plan_cache.py NEW
```

## Seams to test at
- Net interface (Python): every pr03-pr05 test, unchanged
- Plan: cache hit count via a debug counter (net.debug_plan_builds)

## Expected results
- all pr03-pr05 tests pass with no edits to their files
- second net(x) with the same shapes builds no plan; a new batch size builds one; eval after
  train builds one
- peak buffer bytes for the MNIST MLP <= chain version (liveness reuses buffers)

## Validation
```
python -m test.stealth.main                         full suite
test/stealth/nets/test_plan_cache.py                builds per key, peak bytes
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
