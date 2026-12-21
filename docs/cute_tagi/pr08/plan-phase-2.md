# PR08 phase 2: Embedding, PositionalEncoding, V1

design: sec 1, 5.5 (D12) · depends: pr08.1 · branch: cute/pr08

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C15: Embedding returns the batch B from update_batch_size (legacy: block_size), not B*T

## Objective
token embeddings and positional encoding match legacy, with a deterministic embedding backward.

## Scope
in:
- `layers/embedding`: weight [V, E]; forward gather; backward writes delta rows of the touched
  rows only, sorted reduction (no atomics)
- `layers/posenc` (as legacy PositionalEncoding)
- Python input of token ids (int tensor -> Moments with var = 0 at the embedding)
out: tied weights, embedding scale (sec 11)

## Files
```
stealth/
├── include/stealth/layers/embedding.h  posenc.h    NEW
├── src/kern/cpu/embedding.cpp       NEW  gather, sorted delta rows
├── src/kern/cuda/embedding.cu       NEW
├── src/layers/embedding.cpp  posenc.cpp            NEW
└── bindings/embedding.cpp           NEW
pytagi/stealth/
├── embedding.py                     NEW
└── positional_encoding.py           NEW
test/stealth/
├── legacy_map.py                    + Embedding
├── layers/test_embedding.py         NEW
└── layers/test_posenc.py            NEW
```

## Seams to test at
- Layer interface vs legacy Embedding / PositionalEncoding; torch nn.Embedding (T1)

## Expected results
- 3-way within D2: fwd, dparam; repeated tokens in a batch sum correctly
- run twice bit-equal (embedding backward)
- T1, T3 for Embedding [V, E]

## Validation
```
test/stealth/layers/test_embedding.py
test/stealth/layers/test_posenc.py
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k embedding,posenc
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
