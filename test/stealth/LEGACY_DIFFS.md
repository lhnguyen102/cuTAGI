# Legacy differences

Ledger of cases where stealth matches the float64 reference (ref64) but legacy cuTAGI does not
(design sec 9). One row per finding; the decision says whether stealth fixes the bug or matches
legacy.

| test | ref64 vs legacy | decision |
|---|---|---|
| test_act_elementwise (leaky_relu, cpu) | legacy CPU LeakyReLU::forward passes (start_chunk, end_chunk, alpha) to (alpha, start_chunk, end_chunk): the loop runs 0 times and the output is the stale buffer. legacy CUDA matches ref64 | fix: stealth matches ref64 and legacy CUDA; the CPU test has no legacy oracle |
| test_act_elementwise (softplus) | legacy binds Softplus as cutagi.MixtureSoftplus, so pytagi.nn.Softplus() raises AttributeError. the layer itself matches ref64 | fix: pytagi.stealth.Softplus; the test builds legacy from cutagi.MixtureSoftplus |
| test_softplus_below_minus_5_matches_ref64 | legacy softplus mu = logf(1 + expf(x)): 1 + e^x rounds in float32, max rel error 0.17 at x = -15 (cpu, cuda). stealth log1pf(expf(x)): 1.2e-7 | fix: stealth uses log1pf |
