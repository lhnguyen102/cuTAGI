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
