# PR02 results

## Phase 1

```
command                                           result
python -m test.stealth.main --cpu -k moment_gemm  6 pass
python -m test.stealth.main                       12 pass
python -m test.py_unit.main                       68 OK (base 68)
build/run_tests                                   127 pass (base 127)
```

cpu adapter vs ref64: largest |error| / D2 tolerance on the inputs of test_moment_gemm.py
(`Operands`, fwd without bias). 1.0 = at the gate.
```
(M, N, K)         fwd mu   fwd var  bwd_in dmu  bwd_in dvar  bwd_par dmu  bwd_par dvar
(1, 1, 1)         0.004    0.002    0.000       0.003        0.005        0.000
(3, 5, 7)         0.019    0.010    0.009       0.008        0.014        0.011
(127, 33, 65)     0.057    0.050    0.043       0.035        0.076        0.060
(256, 512, 768)   0.238    0.176    0.158       0.151        0.139        0.115
(1, 10, 784)      0.097    0.056    0.016       0.017        0.009        0.019
```

## Phase 2

```
command                                           result
python -m test.stealth.main -k moment_gemm        14 pass (6 cpu, 8 cuda)
python -m test.stealth.main                       20 pass
python -m test.py_unit.main                       68 OK (base 68)
build/run_tests                                   127 pass (base 127)
compute-sanitizer memcheck, racecheck             0 errors, 0 hazards (3 ops, 6 shapes up to
                                                  (127, 33, 65) and (1, 10, 784))
```

cuda adapter vs ref64: largest |error| / D2 tolerance, same inputs as phase 1. 1.0 = at the gate.
```
(M, N, K)         fwd mu   fwd var  bwd_in dmu  bwd_in dvar  bwd_par dmu  bwd_par dvar
(1, 1, 1)         0.004    0.002    0.000       0.007        0.005        0.000
(3, 5, 7)         0.018    0.014    0.008       0.008        0.009        0.011
(127, 33, 65)     0.048    0.062    0.046       0.035        0.058        0.059
(256, 512, 768)   0.238    0.249    0.137       0.151        0.138        0.111
(1, 10, 784)      0.091    0.105    0.014       0.018        0.009        0.019
(128, 64, 8)      0.036    0.029    0.058       0.038        0.055        0.055
(129, 65, 9)      0.031    0.029    0.080       0.041        0.056        0.049
```

B2, ms/call, default Cfg (128 x 64 x 8, 2 stages, FP32 SIMT), RTX 3090 Ti. median of 5 x 50 calls.
fwd without bias.
```
(M, N, K)                  fwd    bwd_in   bwd_par
(1024, 768, 768)         0.425     0.323     0.182
(1024, 3072, 768)        0.990     1.261     0.677
(1024, 768, 3072)        1.554     0.854     0.670
(128, 100, 784)          0.195     0.030     0.028
(8192, 64, 576)          0.169     0.206     1.470
```
- no split-K: one thread block walks the whole sum. (8192, 64, 576) bwd_par = 5 blocks x 1024
  depth tiles, 1.470 ms; fwd on the same shape = 64 blocks x 72 tiles, 0.169 ms

## Phase 3

```
command                                             result
build/stealth_tests                                 9 pass
python -m test.stealth.main -k moment_gemm          16 pass (6 cpu, 10 cuda)
TAGI_TUNE=off python -m test.stealth.main -k ...    16 pass
python -m test.stealth.main                         22 pass
python -m test.py_unit.main                         68 OK (base 68)
build/run_tests                                     127 pass (base 127)
compute-sanitizer memcheck, racecheck               0 errors, 0 hazards (3 ops, all 11 Cfg, 6 shapes
                                                    up to (127, 33, 65) and (1, 10, 784))
```

largest |error| / D2 tolerance over the 7 test shapes, per Cfg. 1.0 = at the gate. the 4 unsplit
tiles are bit-equal to each other, so they share a row.
```
Cfg                  fwd mu   fwd var  bwd_in dmu  bwd_in dvar  bwd_par dmu  bwd_par dvar
unsplit (4 tiles)    0.234    0.248    0.137       0.151        0.138        0.111
split2 (3 tiles)     0.191    0.118    0.166       0.071        0.121        0.062
split4 (3 tiles)     0.118    0.062    0.126       0.042        0.084        0.035
cublas               0.145    0.035    0.122       0.062        0.121        0.062
```

B2: [b2_results.md](b2_results.md), RTX 3090 Ti, CUDA 12.8, fwd without bias. tuned <= cuBLAS in
all 15 rows; in 12 of them cuBLAS is the tuned Cfg, so the two are one measurement.

best CuTe Cfg vs cuBLAS, separate run, ms/call (minimum of 4 x 20 calls):
```
(M, N, K)            op        best CuTe                cublas   CuTe / cuBLAS
(1024, 768, 768)     fwd       0.336  128x64x8_split4    0.229   1.5
                     bwd_in    0.232  128x128x8          0.142   1.6
                     bwd_par   0.185  128x64x8           0.142   1.3
(1024, 3072, 768)    fwd       0.952  128x64x8           0.658   1.4
                     bwd_in    0.833  128x64x8_split4    0.420   2.0
                     bwd_par   0.648  128x64x8_split2    0.442   1.5
(1024, 768, 3072)    fwd       0.992  128x64x8_split4    0.694   1.4
                     bwd_in    0.682  128x128x8          0.427   1.6
                     bwd_par   0.647  128x64x8_split2    0.442   1.5
(128, 100, 784)      fwd       0.030  64x32x8_split4     0.030   1.0
                     bwd_in    0.016  64x32x8            0.014   1.1
                     bwd_par   0.012  128x64x8_split4    0.016   0.8
(8192, 64, 576)      fwd       0.168  128x64x8           0.218   0.8
                     bwd_in    0.175  128x128x8          0.083   2.1
                     bwd_par   0.189  64x32x8_split4     0.159   1.2
```
- split-K cuts the phase 2 outlier, (8192, 64, 576) bwd_par, from 1.46 ms (default) to 0.19 ms
- cuBLAS bwd_in computes mu_b^2 on each call; the legacy Linear reuses the one from its forward

registry choice, prototype timings on the 15 B2 rows (minimum of 5 x 20 calls):
- 3 stages vs 2: 128x64x8 is 0-10% slower, 64x64x8 between 2% faster and 5% slower
- tile depth 16 vs 8 at 64x64: between 7% faster and 3% slower
- 128x128x8 with 3 stages or depth 16, and 128x64x16, exceed the 48 KB static limit
- split-K of 128x128x8 never beat cuBLAS on the 30 op x shape pairs tried: not in the registry

tuner, picks over 40 fresh caches x 15 keys while another process ran 2-12 ms GPU bursts:
```
timed runs per Cfg   wrong picks     time per key, idle GPU
3                    13 / 600        <= 0.07 s
10                   0 / 600         <= 0.18 s (1.2 s for the 15 keys)
```
with 3 runs and no synthetic load: 0 / 900, but one B2 run picked 128x64x8 (0.753 ms) over cuBLAS
(0.459 ms) for bwd_par (1024, 768, 3072).

readout (1024, 50267, 768), ms/call, Cfgs allowed by no_split_k vs cuBLAS:
```
Cfg          fwd     bwd_in   bwd_par
128x64x8     15.76   20.33     9.18
128x128x8    13.22   13.03    11.47
64x64x16     19.08   18.04    13.11
64x32x8      28.08   24.81    18.13
cublas        9.74    5.41     6.24
```
