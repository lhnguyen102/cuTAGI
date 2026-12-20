# PR05 phase 1: ObservationModel gaussian, heteroscedastic, from_grad

design: sec 5.7, D10 · depends: pr04 · branch: cute/pr05

## Changes from earlier PRs
none. found here: C22 (adapter holds y; kern/observation.h; --fmad=false)

## Objective
`net.observe(y, model)` writes the output delta at the readout, for the three dense models,
with the same numbers as legacy OutputUpdater and with from_grad as the general form.

## Scope
in:
- `observation.h`: ObservationModel::delta; adapters Gaussian(R), Heteroscedastic, FromGrad(g, P)
- Net.observe(single readout); Python `ObservationModel.{gaussian, heteroscedastic, from_grad}`
- rules: NaN obs or non-finite delta -> 0; P < 0 -> error; g = P = 0 -> 0
out: hrc (phase 2), several readouts (pr06.2), OutputUpdater shim (phase 3)

## Files
```
stealth/
├── include/stealth/observation.h    NEW  ObservationModel, Gaussian, Heteroscedastic, FromGrad
├── src/observation.cpp              NEW  cpu + cuda
├── src/net.cpp                      + observe
└── bindings/observation.cpp         NEW
pytagi/stealth/
├── observation.py                   NEW  ObservationModel factory
└── sequential.py                    + observe
test/stealth/
├── ref64/observation.py             NEW
└── layers/test_observation.py       NEW  O1 O2 O4 O5 O6
```

## Seams to test at
- ObservationModel interface through net.observe (Python)
- legacy OutputUpdater.update / update_heteros on the same output moments

## Expected results
```
O1 gaussian incl. NaN obs, var+R -> 0       vs legacy update, ref64     rtol 1e-6
O2 heteroscedastic                           vs legacy update_heteros    rtol 1e-6
O4 from_grad(g=(y-mu)/R, P=1/R)              vs gaussian(R)              rtol 1e-6
O5 g=P=0 -> 0; P<0 -> error; dvar <= 0       ref64                       exact
O6 continuous A<0 == gaussian obs at 2mu-a   gaussian                    rtol 1e-6
```

## Validation
```
test/stealth/layers/test_observation.py    O1 O2 O4 O5 O6 x {cpu, cuda}
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k observation
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
