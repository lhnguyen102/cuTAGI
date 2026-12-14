# Plan changes

Read this before starting any PR. One entry per change found while implementing a PR that
alters the design, an interface, or a later PR's plan. Newest first.

## Rules

- the PR that finds the change, in the same pull request:
  1. adds an entry here
  2. edits the affected later `prNN/plan-phase-N.md` files (scope, files, expected results)
     and adds the entry id under their "Changes from earlier PRs"
  3. updates `2026-12-13_design.md` if a decision or an interface changed (new D-number)
- measured numbers (benchmarks, accuracy, CE) go to `prNN/results.md`, not here
- no entry for changes that stay inside one phase

## Entry format

```
### C<n>  <date>  found in prNN.phase  ->  affects prAA, prBB
what:   the change, one or two lines
why:    the fact that forced it (test, measurement, legacy behaviour)
edited: files changed (design sections, phase files)
```

## Entries

### C3  2026-12-13  found in pr01.2  ->  affects pr02 (first D2 callers)
what:   D2 (|mu_a||mu_b|)_row = max over k, n of |mu_a[m,k] mu_b[k,n]| per output row m
why:    D2 did not say max, mean or sum; the sum over K gives a gate ~K^1.5 looser (Ha: max)
edited: 2026-12-13_design.md D2; test/stealth/tolerance.py docstring

### C2  2026-12-13  found in pr01.2  ->  affects every later phase's legacy test count
what:   test/py_unit/main.py discovers only test/py_unit (was: the current directory). exception
        to D9 "legacy untouched"
why:    run from the repo root it also ran test/stealth: 74 tests instead of base 68, so "same
        pass count as base" would drift as stealth tests are added
edited: test/py_unit/main.py; no phase file (the legacy count stays 68); D9 text kept: only
        the test runner changed, no legacy layer, kernel or binding

### C1  2026-12-13  found in pr01.1  ->  affects design only
what:   the pybind module is the top-level `cutagi_stealth`, not the submodule `cutagi.stealth`
why:    separate CMake target (sm 80;86) next to legacy `cutagi` (75;80;86); pr01.1 and pr02.1
        already name it `cutagi_stealth`. no D-number: naming fix, no decision changed
edited: 2026-12-13_design.md sec 3, 4, 10
