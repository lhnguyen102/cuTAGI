# PR05 phase 2: hrc on GPU (O3)

design: sec 5.7 (hrc), ADR 0001 (1-based unit ids) · depends: pr05.1 · branch: cute/pr05

## Changes from earlier PRs
C22: the C++ adapter holds its observation, so Hrc(tree, labels) is built per observe from
Python `ObservationModel.hrc(tree)`; delta(Ctx, out, d); kernels next to kern/observation.h
found here: C23 (hrc(num_classes, var); path from the label, no table; dense output only;
legacy label_to_obs is 0.045 ms, not 19 ms)

## Objective
hierarchical softmax observation runs on the GPU from labels, with the same path units and
deltas as legacy.

## Scope
in:
- Hrc(num_classes, labels, var_obs) adapter (C22, C23): labels -> path unit indices + observations
  on GPU (1-based ids, as legacy);
  gaussian delta on the path units only
- `model.indices(y)` for set_output_indices (used by sparse readout in pr08.3)
out: sparse readout itself (pr08.3)

## Files
```
stealth/
├── include/stealth/observation.h    + Hrc, hrc_path_units
├── include/stealth/kern/observation.h + HrcTree, observe_hrc (C23)
├── include/stealth/kern/provider.h  + observe_hrc
├── src/observation.cpp              + Hrc, tree from num_classes
├── src/kern/observation_math.h      + hrc_unit_at, hrc_obs_at
├── src/kern/{cpu,cuda}/observation.* + observe_hrc
└── bindings/observation.cpp         + Hrc, hrc_path_units
pytagi/stealth/observation.py        + hrc, indices(y)
test/stealth/layers/test_observation.py + O3
docs/cute_tagi/pr05/results.md       NEW  O3 time
```

## Seams to test at
- ObservationModel interface (net.observe with hrc)
- legacy HRCSoftmax label_to_obs + OutputUpdater.update_using_indices

## Expected results
- O3: indices bit-equal to legacy label_to_obs for 10 and 50267 classes; deltas rtol 1e-6
- label_to_obs time for B*T = 1024, 50267 classes: GPU < 1 ms (legacy CPU 0.045 ms cached, C23)

## Validation
```
test/stealth/layers/test_observation.py    + O3
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k observation
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
