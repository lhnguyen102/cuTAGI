# PR13 phase 2: delete ported legacy, CPU loops -> test/reference

design: sec 10 (cutover 2-4) · depends: pr13.1 · branch: cute/pr13

## Changes from earlier PRs
none

## Objective
the legacy code of every ported layer is gone; DDP still works;
the legacy CPU loops stay available as the V1 oracle.

## Scope
in:
- rm legacy .h/.cpp/.cu/.cuh, pybind and pytagi/nn/<layer>.py of ported layers, except files that
  DDP includes; the kept list is written
  in pr13/results.md before deleting
- move legacy CPU loops of ported layers to test/reference/; V1 tests read them there
- remove `PYTAGI_LEGACY` switch
out: porting DDP (later)

## Files
```
include/  src/                       - ported layers (keep DDP + what it includes)
src/bindings/                        - ported layer bindings
pytagi/nn/<layer>.py                 - ported layers
pytagi/nn/__init__.py                - PYTAGI_LEGACY switch
test/reference/                      NEW  legacy CPU loops of ported layers
test/stealth/legacy_map.py           reads test/reference
docs/cute_tagi/pr13/results.md       + kept list, .cu / kernel counts
```

## Seams to test at
- user interface (pytagi.nn), C++ test binary, stealth suite

## Expected results
- the build passes; .cu count and kernel count drop (recorded: before 20 .cu / 213 kernels)
- python -m test.py_unit.main: same pass count as phase 1 (DDP tests included; LSTM tests now run on stealth)
- stealth V1 tests pass against test/reference

## Validation
```
python -m test.stealth.main
python -m test.py_unit.main && ./build/run_tests
bash test/stealth/smoke_examples.sh
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main
python -m test.py_unit.main && ./build/run_tests
bash test/stealth/smoke_examples.sh
then: merge feat/cute-tagi -> main (one PR)
```
