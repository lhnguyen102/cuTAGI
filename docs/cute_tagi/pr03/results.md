# PR03 results

## Phase 1

```
command                                             result
python -m test.stealth.main -k linear               9 pass (3 cpu, 4 cuda, 2 init)
python -m test.stealth.main                         48 pass (22 before this phase)
TAGI_TUNE=off python -m test.stealth.main           48 pass
python -m test.stealth.main --cpu                   24 pass, 24 skipped
build/stealth_tests                                 9 pass
python -m test.py_unit.main                         68 OK (base 68)
build/run_tests                                     127 pass (base 127)
compute-sanitizer memcheck, racecheck               0 errors, 0 hazards (2-layer nets up to
                                                    129-65-10, batch 1 to 128)
```

Linear, largest |error| / D2 tolerance over 16 cases: 4 shapes x batch 1, 64 x bias on, off.
1.0 = at the gate. fwd, input delta and weight delta: the larger of mean and variance.
```
                        fwd      input delta   weight delta   bias delta
cpu   vs ref64          0.223    0.084         0.073          0.069
      vs legacy cpu     0.023    0.000         0.019          0.013
cuda  vs ref64          0.085    0.056         0.086          0.069
      vs legacy cuda    0.122    0.060         0.092          0.013
```

- legacy does not give the parameter deltas of a CUDA layer to Python. the test reads them from one
  legacy step that starts at mu = 0, var = 1e-30 with clipping disabled
  (`Case.legacy_param_deltas`)
- Linear(7, 3), batch 4, cuda: 0.042-0.046 ms per forward + set_delta_z + backward, incl. host
  copies; 0.047 ms with TAGI_TUNE=off

## Phase 2

```
command                                             result
python -m test.stealth.main -k linear               13 pass (4 new: step, hidden var decay x cpu, cuda)
python -m test.stealth.main -k state_dict           10 pass (5 x cpu, cuda)
python -m test.stealth.main                         68 pass (48 before this phase)
TAGI_TUNE=off python -m test.stealth.main           68 pass
python -m test.stealth.main --cpu                   34 pass, 34 skipped
build/stealth_tests                                 9 pass
python -m test.py_unit.main                         68 OK (base 68)
build/run_tests                                     127 pass (base 127)
compute-sanitizer memcheck                          0 errors (TestSequentialCuda, TestStateDictCuda)
compute-sanitizer racecheck                         0 hazards (TestSequentialCuda)
```

Linear params after one step, largest |error| / gate over 17 cases (the 16 of phase 1 + Linear(7, 3)
at batch 300, default cap 3) x cap factor {default, 20},
var decay tau 1000. gate: rtol 1e-5 on |param before| + |applied delta|, plus the D2 atol of the
mean delta. readout: the Linear alone (no decay); hidden: Linear -> identity Linear (decayed).
```
                        readout   hidden
cpu   vs ref64          0.070     0.070
      vs legacy cpu     0.012     0.012
cuda  vs ref64          0.082     0.082
      vs legacy cuda    0.059     0.059
```

- clipping in these cases: default cap at batch 1 (0.1) clips no delta; cap 20 at batch 1 clips
  62-74% of the mean deltas; batch 64 (cap 2) clips 81-88%, and most variances hit the 1e-5 floor
