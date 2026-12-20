# Legacy differences

Ledger of cases where stealth matches the float64 reference (ref64) but legacy cuTAGI does not
(design sec 9). One row per finding; the decision says whether stealth fixes the bug or matches
legacy.

| test | ref64 vs legacy | decision |
|---|---|---|
| test_act_elementwise (leaky_relu, cpu) | legacy CPU LeakyReLU::forward passes (start_chunk, end_chunk, alpha) to (alpha, start_chunk, end_chunk): the loop runs 0 times and the output is the stale buffer. legacy CUDA matches ref64 | fix: stealth matches ref64 and legacy CUDA; the CPU test has no legacy oracle |
| test_act_elementwise (softplus) | legacy binds Softplus as cutagi.MixtureSoftplus, so pytagi.nn.Softplus() raises AttributeError. the layer itself matches ref64 | fix: pytagi.stealth.Softplus; the test builds legacy from cutagi.MixtureSoftplus |
| test_act_mixture (mixture_relu, mixture_sigmoid, mixture_tanh) | legacy var = E[a^2] - E[a]^2 sums float32 terms of size (\|mu\| + 1)^2: rel error 1.7e-3 (MixtureReLU, mu 3, var 2.4e-4), 0.21 (MixtureSigmoid), 0.61 (MixtureTanh, mu -3, var 0.28: legacy gives the 1e-6 floor, ref64 2.6e-6). stealth takes the moments of the clamped normal about the clamp point: rel 1e-4 at most, abs 2.6e-10 | fix: stealth matches ref64; vs legacy var gate atol 1e-6 ((\|mu\| + 1)^2 + var) |
| test_act_mixture (mixture_tanh, cuda) | legacy CUDA MixtureTanh var uses mu_a and mu_z where legacy CPU and the math have mu_a^2 and mu_z^2: var 1e-6 (the floor) where ref64 is 0.68 (mu -0.75, var 4) | fix: stealth matches ref64 and legacy CPU; the CUDA test compares mu and jcb only |
| test_act_mixture (mixture_sigmoid, cuda) | legacy CUDA MixtureSigmoid floors mu_a at 1e-7 before its var uses it (wrong for mu < 0), and floors var at 1e-7 (CPU 1e-6): var 1e-7 where ref64 is 0.16 (mu -1, var 4) | fix: stealth matches ref64 and legacy CPU; the CUDA test compares mu and jcb only |
| test_act_mixture (even_exp) | legacy EvenExp var = e^(2 mu + var) (expf(var) - 1): rel error 1.2e-4 at var 1e-4 (cpu, cuda). stealth expm1f: 5.3e-7 | fix: stealth uses expm1f; vs legacy var gate atol 1e-6 mu_out^2 |
| test_softplus_below_minus_5_matches_ref64 | legacy softplus mu = logf(1 + expf(x)): 1 + e^x rounds in float32, max rel error 0.17 at x = -15 (cpu, cuda). stealth log1pf(expf(x)): 1.2e-7 | fix: stealth uses log1pf |
