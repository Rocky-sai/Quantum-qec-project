# Decoder Pairwise Significance (Permutation Test)

| Decoder A | Decoder B | Mean Accuracy Diff (A-B) | p-value |
|---|---|---:|---:|
| dense_nn | gnn | -0.005250 | 0.399533 |
| dense_nn | hybrid_ai_plus_bitflip | 0.000000 | 1.000000 |
| dense_nn | qldpc_bitflip | -0.020250 | 0.025325 |
| dense_nn | qldpc_pymatching_projected | -0.157750 | 0.005998 |
| dense_nn | repetition_majority | -0.459000 | 0.006331 |
| gnn | hybrid_ai_plus_bitflip | 0.005250 | 0.396868 |
| gnn | qldpc_bitflip | -0.015000 | 0.064312 |
| gnn | qldpc_pymatching_projected | -0.152500 | 0.004998 |
| gnn | repetition_majority | -0.453750 | 0.009330 |
| hybrid_ai_plus_bitflip | qldpc_bitflip | -0.020250 | 0.023326 |
| hybrid_ai_plus_bitflip | qldpc_pymatching_projected | -0.157750 | 0.008664 |
| hybrid_ai_plus_bitflip | repetition_majority | -0.459000 | 0.012996 |
| qldpc_bitflip | qldpc_pymatching_projected | -0.137500 | 0.010330 |
| qldpc_bitflip | repetition_majority | -0.438750 | 0.006664 |
| qldpc_pymatching_projected | repetition_majority | -0.301250 | 0.003332 |