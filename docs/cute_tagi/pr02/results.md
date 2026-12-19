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
