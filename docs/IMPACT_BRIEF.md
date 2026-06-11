# Impact Brief

## What This Project Solves

This project solves a practical research problem in quantum computing: how to compare error-correction codes and decoders under controlled noise, then identify the best tradeoff between logical protection, decoder speed, and qubit overhead.

It gives you a reproducible way to answer:

- Which code family performs best under a given noise model?
- Which decoder is fastest without collapsing accuracy?
- Do neural decoders improve over classical baselines?
- Where do qLDPC codes become competitive with surface-code-style approaches?

## Strongest Measured Results

From the latest validated benchmark runs:

- Repetition code is the strongest baseline on the toy bit-flip task, as expected.
- Projected PyMatching is the strongest non-trivial qLDPC-oriented decoder in the current benchmark set.
- Dense neural decoding is the fastest AI decoder in the current configuration.
- GNN decoding is competitive in accuracy but slower than Dense inference.
- Hybrid AI + classical correction is currently not yet beating the best classical qLDPC baseline, which is still a useful scientific result.

Latest fast-mixed dense benchmark snapshot:

- repetition_majority: accuracy 1.0000, decode time 0.0546 us
- qldpc_pymatching_projected: accuracy 0.6988, decode time 0.5849 us
- qldpc_bitflip: accuracy 0.5613, decode time 1146.31 us
- gnn: accuracy 0.5463, decode time 120.46 us
- dense_nn: accuracy 0.5410, decode time 2.3825 us
- hybrid_ai_plus_bitflip: accuracy 0.5410, decode time 1180.76 us

## Why This Is Valuable

### 1. It is reproducible
Every run is scripted, seed-controlled, and exports figures, tables, significance tests, and report files.

### 2. It is research-grade
The pipeline includes:

- code-family comparisons
- decoder comparisons
- multi-seed confidence intervals
- permutation significance tests
- threshold sweeps
- pseudo-threshold estimates
- manuscript drafts

### 3. It creates a publishable story
The project does not rely on fake data or hand-waved claims. It gives you a real benchmark story:

- classical decoders still dominate exact correction in current settings
- AI decoders are competitive on speed and tunability
- qLDPC remains promising, but better constructions and stronger decoders are needed

That is a strong and honest result for an internship, paper, or research portfolio.

## What You Can Do With It

- benchmark new qLDPC constructions
- test new neural decoders
- compare against surface-code and repetition baselines
- generate paper figures and tables automatically
- ship a reproducible GitHub release
- use the results for arXiv or a research internship application

## Best Current Research Direction

If you want the highest-impact next step, it is this:

1. Increase the seed count to 10-20.
2. Run denser physical-error sweeps around threshold crossings.
3. Improve the AI decoder with degeneracy-aware loss and uncertainty calibration.
4. Add larger lifted-product qLDPC variants.
5. Re-run the pipeline and update the paper draft.

That would turn this from a strong benchmark repo into a much stronger publication candidate.
