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
