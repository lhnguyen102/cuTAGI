# PR05 results

desktop RTX 3090 Ti, CUDA 12.8, Release build.

## Phase 2: O3 hrc time

B*T = 1024 tokens, 50267 classes (16 levels, 50275 units). stealth: `net.observe(labels,
ObservationModel.hrc(50267, 1.0))` on a CUDA net with that output, mean of 101 calls; kernel
times from nsys.

```
step                                            legacy                 stealth
labels -> path ids + obs                        0.045 ms (CPU, cached  0.011 ms (GPU kernel,
                                                numpy table; 70 ms     ids, obs and delta)
                                                on the first call)
delta zero fill, 2 x 206 MB                     reset_zeros            0.43 ms (2 memsets)
whole observe, incl. host copies                                       0.57 ms
```
- gate "GPU < 1 ms": met, 0.57 ms for the whole observe
- the 19 ms of the phase plan was the legacy loop before #149 (C23)

## Phase 3: V4 MNIST, O8 regression

copies of the example loops on both libraries, same seed and batches (C24).
`python -m test.stealth.main -k v4_mnist,o8,output_updater --slow`.

V4 MNIST FNN (784-4096-4096-11, hrc 10 classes, batch 128, 3 epochs, CUDA, seed 0):
```
                    legacy     stealth    gate
test error          3.6294%    3.6195%    |diff| <= 0.2%: met (0.0099%)
```
O8, test RMSE and log-likelihood (LL), seeds 0-4, 50 epochs, batch 10:
```
                              legacy min .. max (mean)          stealth mean
regression (CPU)     RMSE     33.5521 .. 35.6305 (34.8769)      34.8769
                     LL       -444.780 .. -391.348 (-416.019)   -416.019
regression_heteros   RMSE     0.20031 .. 0.20598 (0.20296)      0.20330
(CUDA)               LL       200.19 .. 221.86 (216.02)         217.62
```
- gate (C24): stealth 5-seed mean inside the legacy band: met for all four
- regression: each seed within 6.0e-8 relative of legacy
- regression_heteros per seed (legacy / stealth LL): 220.8 / 216.1, 200.2 / 204.2,
  219.6 / 226.6, 217.6 / 220.3, 221.9 / 220.9. on CPU, seed 2 stays within 1.9e-4 relative
  (mu) of legacy to epoch 20; after that the noise variance falls to 1.5e-5 and the runs part.
  legacy CPU vs legacy CUDA part by as much (seed 0 LL 216.1 vs 220.8)
- legacy: `python -m test.py_unit.main` 68 pass (base 68); `./build/run_tests` 127 pass (base 127)
