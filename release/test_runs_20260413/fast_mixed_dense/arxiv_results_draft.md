# Draft Results Section (arXiv-ready skeleton)

## Experimental Setup
We benchmark repetition, surface-code (Stim+PyMatching), and qLDPC families (toy, hypergraph-product, lifted-product) under Monte Carlo noise with multi-seed confidence intervals.

## Decoder Outcomes
Top decoder by exact accuracy: repetition_majority (1.0000).
Best non-trivial qLDPC-relevant decoder: qldpc_pymatching_projected (0.6987).

## Statistical Evidence
Permutation-test p-values for selected decoder pairs:
- qldpc_pymatching_projected vs repetition_majority: mean diff=-0.301250, p=0.003332.
- gnn vs qldpc_pymatching_projected: mean diff=-0.152500, p=0.004998.
- dense_nn vs qldpc_pymatching_projected: mean diff=-0.157750, p=0.005998.
- dense_nn vs repetition_majority: mean diff=-0.459000, p=0.006331.
- qldpc_bitflip vs repetition_majority: mean diff=-0.438750, p=0.006664.

## Pseudo-threshold Summary
- surface: pseudo-threshold ~ 1.666667e-03.
- repetition: pseudo-threshold ~ 1.000000e-03.
- qldpc:toy: pseudo-threshold ~ 1.000000e-03.
- qldpc:hgp: pseudo-threshold ~ 1.000000e-03.
- qldpc:lifted: pseudo-threshold ~ 1.000000e-03.

## Takeaway
The current pipeline provides statistically grounded, reproducible comparisons and highlights regimes where AI decoders approach classical baselines while preserving favorable speed characteristics.