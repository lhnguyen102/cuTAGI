# PR09 phase 1: S1 attention as one layer, legacy kernels

design: sec 7 (S1, P1-P6) · depends: pr08 · branch: cute/pr09

## Changes from earlier PRs
- C27: every Layer implements repr() and kernel(saved), shown by net.graph()
- C10: Layer has no diagnostics() or set_option() yet: add diagnostics() and its Diag type here
- C20: RowwiseAct and kern::row_act_bwd apply the rank-1 row Jacobian; the score softmax inside
  attention keeps legacy main's diagonal jcb (V1 vs legacy) until rank1_jacobian reaches main
  (D18)

## Objective
MultiheadAttention runs in stealth as one graph node with main's flags and matches legacy over
the full option matrix, before any kernel is changed.

## Scope
in:
- `kern/{cuda,cpu}/attention`: legacy attention kernels copied as-is (stage by stage)
- `layers/attention`: constructor = main's flags (embed_dim, num_heads, num_kv_heads, bias,
  use_rope, rope_theta, max_seq_len, use_causal_mask, center_score_delta); layer keeps its own
  buffers for now
- in_proj backward without the previous layer's jcb (sec 2, P1)
- diagnostics() -> AttentionScores (as main)
- legacy_map.py: fused in_proj (q|k|v rows) -> q/k/v_proj
out: buffer move (phase 2), MomentGemm stages (phase 3), branch-only options (D18)

## Files
```
stealth/
├── include/stealth/
│   ├── kern/attention.h             NEW
│   └── layers/attention.h           NEW
├── src/
│   ├── kern/cpu/attention.cpp       NEW  copied legacy loops
│   ├── kern/cuda/attention.cu       NEW  copied legacy kernels
│   └── layers/attention.cpp         NEW  own buffers, diagnostics
└── bindings/attention.cpp           NEW
pytagi/stealth/attention.py          NEW  MultiheadAttention
test/stealth/
├── legacy_map.py                    + in_proj split
└── layers/test_attention.py         NEW  32-case matrix
```

## Seams to test at
- Layer interface: attention node vs legacy MultiheadAttention, same params
- internal seam: each stage output via diagnostics, used only to bisect a mismatch

## Expected results
- V1 matrix: rope on/off x GQA (kv_heads = heads, heads/2) x causal on/off x remax/softmax x
  center_score_delta on/off = 32 cases; fwd mu, var, input delta, dparam within D2
- B=2, T=8, E=32, H=4 and B=16, T=64, E=768, H=8
- AttentionScores equal to legacy get_attention_scores

## Validation
```
test/stealth/layers/test_attention.py    32 cases x 2 sizes
```

## Done criteria
```
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pytagi2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
bash scripts/compile.sh Release
python -m test.stealth.main -k attention
python -m test.py_unit.main && ./build/run_tests      # legacy, same pass count as base
```
