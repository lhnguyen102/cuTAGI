# PR01 results

## Phase 1

RTX 3090 Ti sm_86, CUDA 12.8 (V12.8.93), cmake 4.5.0, conda env pytagi2 (Python 3.12).

```
item                          value
CUTLASS                       v4.9.0 (extern/cutlass, shallow submodule)
cutagi_stealth._cute_smoke()  32
cutagi_stealth.version()      0.2.1 (pytagi/version.txt)
test.py_unit.main             base 68 OK    -> C++17 68 OK
build/run_tests               base 127 pass -> C++17 127 pass
legacy compiler warnings      base 1 -> C++17 1 (same: src/common.cpp:11 unused getcwd result)
```

## Phase 2

```
command                               result
python -m test.stealth.main           6 pass
python -m test.stealth.main --cpu     6 pass (requires_cuda tests skipped)
python -m test.stealth.main -k bit    1 pass (test_bit_equal_rejects_one_ulp)
test.py_unit.main                     68 OK (was 74 before C2: discovery picked up test/stealth)
build/run_tests                       127 pass
```

## Phase 3

B1 numbers: [b1_results.md](b1_results.md).
```
command                               result
python -m test.py_unit.main           68 OK
build/run_tests                       127 pass
python -m test.stealth.main           6 pass
```
