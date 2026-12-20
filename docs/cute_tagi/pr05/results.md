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
