# PR06 results

desktop RTX 3090 Ti, CUDA 12.8, Release build.

## Phase 1: peak buffer bytes, MNIST MLP

784-100-100-10, ReLU between, B = 64. `net.debug_buffer_bytes` after one forward (+ set_delta_z
and backward in train). chain = the Net before this phase, one buffer per edge: moments of all 6
edges + deltas of the 5 non-input edges. Saved jcb (2 x 64 x 100 floats) is the same in both and not counted.

```
                     bytes      vs chain
chain (pr05)         821,248
plan, train          662,528    -19%
plan, eval           452,608    -45%
```
- the same on cpu and cuda
- train: the output delta takes a free 100-wide slot (best fit), so the inner deltas
  need two more: 1294 (mu, var) pairs per row where an ideal fit needs 1204 (616,448 B, -25%)

## Phase 2: peak buffer bytes after the rewrite of Plan

same net, batch and count as phase 1: 662,528 B train, 452,608 B eval, cpu and cuda, unchanged.
the fan-out sum adds scratch slots only where an edge has more than one reader; a chain has none.
