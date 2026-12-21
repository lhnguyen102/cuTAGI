# CuTe rebuild progress

design: [2026-12-13_design.md](2026-12-13_design.md). terms: GLOSSARY.md "Layer rebuild".
base branch: `feat/cute-tagi` (from origin/main 038435c). each PR merges into it; the branch
merges into main once after PR13.
plan changes found during a PR: [CHANGES.md](CHANGES.md) (read it before starting a PR).
PR branch: `cute/prNN`. each phase = one or more commits that leave every test green, so a PR can
merge after any finished phase.

## Dependencies

```
pr01 -> pr02 -> pr03 -> pr04 -> pr05 -> pr06

pr06 -> pr07 ---------+-> pr12 --+
pr06 -> pr08 -> pr09 -+          |
pr07 -> pr11 --------------------+-> pr13
pr06 -> pr10 --------------------+
```
```
pr01 build        pr05 observation   pr09 attention        pr13 cutover
pr02 gemm         pr06 tracer/plan   pr10 lstm/slstm
pr03 linear       pr07 conv/resnet   pr11 conv transpose
pr04 activations  pr08 norms/embed   pr12 speed
```
after pr06, three tracks run in parallel: pr07 -> pr11, pr08 -> pr09, pr10.

## Status

One row per PR. Each PR updates its own row in the same pull request: `IN PROGRESS` when work starts, `DONE` with the merge date when it merges.

Status: `TODO` · `IN PROGRESS` · `IN REVIEW` · `BLOCKED` · `DONE`

| PR | Title | Status | Phases done | Owner | Link | Updated |
|---|---|---|---|---|---|---|
| [1](pr01/) | Build skeleton: CUTLASS, C++17, test harness, B1 profile | DONE | 3 / 3 | | | 2026-12-13 |
| [2](pr02/) | MomentGemm: CPU, CUDA CuTe, Tuner | DONE | 3 / 3 | | #153 | 2026-12-20 |
| [3](pr03/) | Layer, Linear, Net, Update | IN PROGRESS | 3 / 3 | | | 2026-12-20 |
| [4](pr04/) | Activations | IN PROGRESS | 3 / 3 | | | 2026-12-20 |
| [5](pr05/) | ObservationModel | IN PROGRESS | 3 / 3 | | | 2026-12-20 |
| [6](pr06/) | Tracer, Plan, Module, primitives | IN PROGRESS | 2 / 3 | | | 2026-12-20 |
| [7](pr07/) | Conv2d, BatchNorm2d, pools, ResNet-18 | TODO | 0 / 3 | | | 2026-12-13 |
| [8](pr08/) | LayerNorm, RMSNorm, Embedding, PosEnc, sparse readout | TODO | 0 / 3 | | | 2026-12-13 |
| [9](pr09/) | MultiheadAttention | TODO | 0 / 3 | | | 2026-12-13 |
| [10](pr10/) | LSTM, SLSTM, SLinear, smoother | TODO | 0 / 3 | | | 2026-12-13 |
| [11](pr11/) | ConvTranspose2d, autoencoder | TODO | 0 / 2 | | | 2026-12-13 |
| [12](pr12/) | Fusion, TF32, CUDA graph, V5 speed | TODO | 0 / 3 | | | 2026-12-13 |
| [13](pr13/) | Cutover | TODO | 0 / 2 | | | 2026-12-13 |
