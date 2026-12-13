# PR01 phase 2: test harness, D2 tolerance, ledger

design: sec 9, D2, D8 · depends: pr01.1 · branch: cute/pr01

## Changes from earlier PRs
none

## Objective
every later phase has one place to put tests, one tolerance rule, one float64 reference package
and one ledger for legacy bugs.

## Scope
in:
- `test/stealth/main.py`: unittest discovery under test/stealth, flags `--cpu` (skip CUDA tests)
  and `-k <pattern>`
- `test/stealth/{kern,layers,blocks,nets,ref64}/` packages
- `test/stealth/tolerance.py`:
  `assert_mu_close(new, ref, K, abs_a_abs_b_row)`:  |new-ref| <= 1e-5 |ref| + 1e-6 sqrt(K) row
  `assert_var_close(new, ref, rtol=1e-5)`
  `assert_bit_equal(a, b)`
- `test/stealth/LEGACY_DIFFS.md`: header + columns (test, ref64 vs legacy, decision)
- `test/stealth/devices.py`: `requires_cuda` skip decorator
out: any ref64 math (comes with each op), legacy_map.py (pr03.1)

## Files
```
test/stealth/
├── __init__.py  main.py             NEW  --cpu, -k
├── devices.py                       NEW  requires_cuda
├── tolerance.py                     NEW  assert_mu_close, assert_var_close, assert_bit_equal
├── test_tolerance.py                NEW
├── LEGACY_DIFFS.md                  NEW
├── kern/  layers/  blocks/  nets/   NEW  empty packages
└── ref64/__init__.py                NEW
```

## Seams to test at
- tolerance functions: plain Python interface

## Expected results
- tolerance tests: mu near 0 with cancellation passes with atol, fails without it; var with a
  1e-4 relative error fails; NaN fails every check
- `python -m test.stealth.main --cpu` runs on a machine without a GPU

## Validation
```
test/stealth/test_tolerance.py   6 cases: pass/fail pairs for mu, var, bit-equal, NaN
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main            # 6 tests, all pass
python -m test.stealth.main --cpu      # same 6 pass
python -m test.stealth.main -k bit     # runs only the bit-equal case
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
