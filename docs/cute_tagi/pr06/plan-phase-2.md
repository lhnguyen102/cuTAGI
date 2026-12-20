# PR06 phase 2: Module + primitives + fan-out + several readouts

design: sec 5.4, 5.8, D6, D21 · depends: pr06.1 · branch: cute/pr06

## Changes from earlier PRs
C22: an ObservationModel adapter holds its y; Net::observe(model) takes one readout. several
readouts: Net::observe(list of (readout, model)); Python net.observe({out: (y, model)}) builds
each adapter from its y
C25: Module traces through Net's TraceFn (input shapes -> Tape), as Sequential's _trace_chain
does. Plan::build throws on fan-out and Net::plan_for requires one input and one output: lift
both here. a delta read by several nodes (or by a node and the caller) lives from the first
consumer's backward to the writer's. net-input deltas are Net buffers outside the pool, one per
input, passed to Plan::backward. Plan::backward skips a node whose output has no delta,
param_delta too: a Module node that nothing reads would keep a stale param delta; zero it or
reject such a trace

## Objective
users write PyTorch-style forward() with skips and several outputs; backward sums fan-out deltas
and observe handles several readouts.

## Scope
in:
- Python `Module`: attribute layers, user forward(), traced via Tracer.call
- primitives: add (`+`), mul_const (`* c`), reshape, flatten, permute, split, cat
- Plan.backward fan-out sum in fixed node order
- net(x) returns a tuple for several outputs; net.observe({out: (y, model)}); unobserved -> 0
out: GMA mul (deferred), graph/inspect (phase 3)

## Files
```
stealth/
├── include/stealth/layers/primitives.h  NEW  add, mul_const, views, cat
├── src/layers/primitives.cpp        NEW
├── src/plan.cpp                     + fan-out sum, several outputs
└── src/net.cpp                      + observe several readouts
pytagi/stealth/
├── module.py                        NEW  Module, tracing calls
├── moments.py                       + __add__, __mul__, reshape, permute, split, cat
└── sequential.py                    built on Module
test/stealth/
├── ref64/primitives.py              NEW
├── layers/test_primitives.py        NEW
├── blocks/test_fanout.py            NEW
└── layers/test_observation.py       + O7
```

## Seams to test at
- Net interface with Module nets; primitives through Layer interface
- ref64 for each primitive

## Expected results
- each primitive fwd/bwd: cpu, cuda, ref64 within D2; views copy no data
  (same device pointer)
- y = ReLU(Linear(x)) + x: values of design sec 2 example; input delta = sum of both paths
- O7: two readouts observed separately == one concatenated readout with legacy set_delta_z,
  trunk deltas + params after step rtol 1e-5

## Validation
```
test/stealth/layers/test_primitives.py
test/stealth/blocks/test_fanout.py
test/stealth/layers/test_observation.py   + O7
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k primitives,fanout,observation
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
