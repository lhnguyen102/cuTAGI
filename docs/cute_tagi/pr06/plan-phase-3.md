# PR06 phase 3: graph/inspect, ResNetBlock/LayerBlock shims, V2 MLP block

design: sec 5.6 (graph), 5.8 (shims), 9 (V2) · depends: pr06.2 · branch: cute/pr06

## Changes from earlier PRs
- C17: params after a step use assert_v3_param_close: rtol 1e-4 of before and of the delta
- C25: a plan frees an edge after its last reader (an act input, any edge in eval) and later
  deltas reuse its slot. inspect needs those edges kept: e.g. a PlanKey bit that keeps every
  edge to the end
- C26: a view node has no slot: Plan::edge of its output is a part of its input's slot, so
  inspect reads it there. node paths: Net holds NamedLayers (layer path); primitives are made
  per trace and have no path, so graph() names them by kind + node id. Module exists
  (pytagi/stealth/module.py): ResNetBlock / LayerBlock subclass it

## Objective
users can see the traced graph and read any node's moments, and old scripts using
ResNetBlock / LayerBlock run on stealth.

## Scope
in:
- net.graph() (text + json: id, node path, layer, reads, shape, kernel, params, fan-out)
- net.inspect("<path>") -> Moments of that node after the last step
- `pytagi.stealth.{ResNetBlock, LayerBlock}` built on Module (same constructor args as legacy)
out: conv ResNet (pr07.3)

## Files
```
stealth/src/plan.cpp                 + graph(text | json), inspect
pytagi/stealth/
├── sequential.py                    + graph, inspect
└── blocks.py                        NEW  ResNetBlock, LayerBlock shims
test/stealth/
├── nets/test_graph_inspect.py       NEW
└── blocks/test_v2_mlp_block.py      NEW
```

## Seams to test at
- Net interface (Python): graph, inspect
- legacy ResNetBlock(LayerBlock(Linear, ReLU, Linear)) vs stealth shim, same params

## Expected results
- graph() lists every node once; json round-trips through json.loads
- inspect of the Add node == mu, var computed by hand from inspect of its inputs
- V2: MLP residual block, 1 step: output, input delta, params rtol 1e-4 vs legacy (C17)

## Validation
```
test/stealth/nets/test_graph_inspect.py
test/stealth/blocks/test_v2_mlp_block.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k graph_inspect,v2
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
