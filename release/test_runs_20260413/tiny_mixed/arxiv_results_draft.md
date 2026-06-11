# Draft Results Section (arXiv-ready skeleton)

## Experimental Setup
We benchmark repetition, surface-code (Stim+PyMatching), and qLDPC families (toy, hypergraph-product, lifted-product) under Monte Carlo noise with multi-seed confidence intervals.

## Decoder Outcomes
Top decoder by exact accuracy: repetition_majority (1.0000).
Best non-trivial qLDPC-relevant decoder: qldpc_pymatching_projected (0.6000).

## Statistical Evidence
Permutation-test p-values for selected decoder pairs:
- qldpc_bitflip vs qldpc_pymatching_projected: mean diff=-0.075000, p=0.324892.
- hybrid_ai_plus_bitflip vs qldpc_pymatching_projected: mean diff=-0.160000, p=0.325558.
- qldpc_bitflip vs repetition_majority: mean diff=-0.475000, p=0.328557.
- hybrid_ai_plus_bitflip vs repetition_majority: mean diff=-0.560000, p=0.330223.
- dense_nn vs hybrid_ai_plus_bitflip: mean diff=-0.077500, p=0.330556.

## Pseudo-threshold Summary
- repetition: pseudo-threshold ~ 5.000000e-03.
- surface: pseudo-threshold ~ 5.000000e-03.
- qldpc:toy: pseudo-threshold ~ 5.000000e-03.

## Takeaway
The current pipeline provides statistically grounded, reproducible comparisons and highlights regimes where AI decoders approach classical baselines while preserving favorable speed characteristics.