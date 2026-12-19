# B2: MomentGemm, ms per call

default = 128x64x8, cuBLAS = the legacy method, one call per matrix product. Median of 5 x 50 calls.

| op | (M, N, K) | default | cuBLAS | tuned | tuned Cfg |
|---|---|---:|---:|---:|---|
| fwd | (1024, 768, 768) | 0.412 | 0.235 | 0.235 | cublas |
| fwd | (1024, 3072, 768) | 1.050 | 0.678 | 0.678 | cublas |
| fwd | (1024, 768, 3072) | 1.554 | 0.774 | 0.774 | cublas |
| fwd | (128, 100, 784) | 0.211 | 0.031 | 0.031 | 64x32x8_split4 |
| fwd | (8192, 64, 576) | 0.170 | 0.227 | 0.170 | 128x64x8 |
| bwd_in | (1024, 768, 768) | 0.322 | 0.143 | 0.143 | cublas |
| bwd_in | (1024, 3072, 768) | 1.226 | 0.433 | 0.433 | cublas |
| bwd_in | (1024, 768, 3072) | 0.816 | 0.438 | 0.438 | cublas |
| bwd_in | (128, 100, 784) | 0.031 | 0.014 | 0.014 | cublas |
| bwd_in | (8192, 64, 576) | 0.194 | 0.093 | 0.093 | cublas |
| bwd_par | (1024, 768, 768) | 0.187 | 0.144 | 0.144 | cublas |
| bwd_par | (1024, 3072, 768) | 0.673 | 0.459 | 0.459 | cublas |
| bwd_par | (1024, 768, 3072) | 0.673 | 0.437 | 0.437 | cublas |
| bwd_par | (128, 100, 784) | 0.029 | 0.016 | 0.012 | 128x64x8_split4 |
| bwd_par | (8192, 64, 576) | 1.453 | 0.161 | 0.161 | cublas |
