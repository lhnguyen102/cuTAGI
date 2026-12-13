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

(none yet)
