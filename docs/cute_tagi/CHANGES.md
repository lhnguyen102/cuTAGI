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

### C9  2026-12-19  found in pr02.3  ->  affects design only
what:   the tuner times each candidate 10 times, not 3 (1 warmup kept)
why:    the desktop shares the GPU. with 3 runs a B2 run picked and cached a Cfg 1.6x slower than
        cuBLAS; under a synthetic load 3 runs gave wrong picks, 10 gave none (pr02/results.md)
edited: 2026-12-13_design.md sec 5.3

### C8  2026-12-19  found in pr02.3  ->  affects pr08 (phase 3), pr12 (phases 1, 2, 3)
what:   on large shapes cuBLAS is faster than every fused CuTe Cfg, so the tuner picks it: large
        GEMMs run at legacy speed, not 1.1-1.3x faster. registry = 10 CuTe Cfg + cuBLAS, all with
        2 stages and <= 48 KB shared memory, no smem filter. no_split_k excludes cuBLAS, so the
        dense readout is slower than legacy
why:    measured, pr02/results.md phase 3: cuBLAS vs best CuTe, 3 stages vs 2, tile depth 16 vs 8,
        readout
edited: 2026-12-13_design.md sec 5.2, 5.3, 6; pr08/plan-phase-3.md, pr12/plan-phase-{1,2,3}.md

### C7  2026-12-19  found in pr02.3  ->  affects pr03 (phase 1), pr08 (phase 3)
what:   kern::cuda::moment_gemm_* take (Cfg, Workspace&); Workspace (stealth/workspace.h) holds the
        split-K and cuBLAS temporaries and is owned by the caller. Tuner::pick passes
        run_candidate only the Cfg; tune::pick_moment_gemm_* own the scratch outputs. no kernel
        has beta=1, so the "beta=1 after tuning" check of pr02.3 has no subject and is not written
why:    one shared buffer inside kern:: would race once there are several streams. a Tuner without
        CUDA is testable with a fake kernel. pick_* receive only the layout of the real output,
        so a timed run cannot write it (D16). nothing in pr03-pr13 asks for an accumulating GEMM
edited: 2026-12-13_design.md sec 5.2, 5.3; pr03/plan-phase-1.md, pr08/plan-phase-3.md

### C6  2026-12-19  found in pr02.2  ->  affects pr03 (phase 1)
what:   kern:: functions take Provider (kern/provider.h) but no Stream: kern::cuda runs on the
        default stream. pr03.1 adds the Stream argument together with Ctx
why:    nothing before Ctx (pr03.1) owns a stream, so the argument would have no caller
edited: 2026-12-13_design.md sec 5.2; pr03/plan-phase-1.md

### C5  2026-12-19  found in pr02.1  ->  affects pr02 (phase 2), pr12 (phase 2)
what:   MomentsView / MomentsDeltaView = plain struct: two pointers + MatrixLayout {rows, cols,
        row_stride, col_stride}. not a CuTe tensor pair. the CUDA kernels build cute::Tensor
        from it inside the .cu files. two strides cannot express im2col, so the implicit
        im2col layout (pr12.2) is a cute::Layout on the CUDA side, not in moments_view.h
why:    CuTe headers do not compile without the CUDA toolkit, and the CPU adapter takes the same
        views. CI builds CPU-only wheels (macOS, Windows); cutagi_stealth is not in them yet
edited: 2026-12-13_design.md sec 5.1, 5.2; pr02/plan-phase-2.md, pr12/plan-phase-2.md

### C4  2026-12-13  found in pr01.3  ->  affects pr12 (V5 baselines)
what:   B1 runs benchmarks/stealth/b1_legacy_step.py (10 warmup + 50 timed train steps, random
        batches, B=128), not the example scripts: ResNet-18 as in cifar_resnet_bench.py, the
        mnist_bench.py MLP re-declared. ms/iter from a plain run, kernel groups from an nsys
        run, 30 s idle before each
why:    resnet18_cifar10.py trains CNN_NET (ResNet-18 commented out); cifar_resnet_bench.py
        (B=256) and mnist_bench.py run full epochs with no step limit or timing and import
        torchvision, which the conda env pytagi2 lacks; hot back-to-back runs differed by 4%
edited: pr01/plan-phase-3 files list (driver + package __init__); design sec 6 (B1 numbers);
        pr12/plan-phase-1.md, pr12/plan-phase-3.md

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
