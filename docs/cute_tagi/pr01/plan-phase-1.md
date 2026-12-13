# PR01 phase 1: CUTLASS, C++17, empty cutagi_stealth

design: sec 4, D5, D9, D15 · depends: - · branch: cute/pr01

## Changes from earlier PRs
none

## Objective
the stealth tree builds next to legacy, with CuTe headers usable, and changes nothing in legacy.

## Scope
in:
- `extern/cutlass` submodule, pinned to a release tag that builds with CUDA 12.8 + C++17
  (tag recorded in pr01/results.md)
- CMakeLists.txt: C++17 / CUDA 17 for all targets; new target `cutagi_stealth`
  (pybind module, CUDA_ARCHITECTURES 80;86); legacy target keeps 75;80;86
- `stealth/{include/stealth,src,bindings}/` with one binding file
- `cutagi_stealth.version()` and `cutagi_stealth._cute_smoke()`: one CUDA kernel that builds a
  `cute::Layout<Shape<_4,_8>>` and returns its size (32)
- `pytagi/stealth/__init__.py`: imports `cutagi_stealth`
out: any math, tests harness (phase 2), legacy file edits except CMakeLists.txt

## Files
```
.gitmodules                          + extern/cutlass
CMakeLists.txt                       C++17; + target cutagi_stealth (sm 80;86)
extern/cutlass/                      NEW submodule
stealth/
├── include/stealth/version.h        NEW
├── src/cute_smoke.cu                NEW  cute::Layout smoke kernel
└── bindings/module.cpp              NEW  PYBIND11_MODULE(cutagi_stealth)
pytagi/stealth/__init__.py           NEW
```

## Seams to test at
- Python import of `cutagi_stealth` (the module's only interface now)

## Expected results
- the build (scripts/compile.sh) builds legacy + stealth with no new warnings in legacy sources
- `_cute_smoke()` returns 32 on the 3090 Ti
- legacy suite pass count equal to base (C++14 -> C++17 changes no legacy result)

## Validation
```
python -c "import cutagi_stealth as s; print(s.version(), s._cute_smoke())"   # -> <ver> 32
python -c "import pytagi.stealth"                                              # no error
```

## Done criteria
```
git submodule update --init extern/cutlass
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -c "import cutagi_stealth as s; assert s._cute_smoke() == 32"
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
