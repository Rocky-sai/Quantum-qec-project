# Project Description

## GitHub Summary

Quantum QEC Project is a reproducible research benchmark for quantum error correction. It compares repetition codes, Stim-based surface codes, and qLDPC families against classical and AI-based decoders under the same simulated noise settings.

The repository answers practical questions:

- Which QEC code family gives the best logical protection for a given noise model?
- Which decoder is fastest without losing too much accuracy?
- Can neural decoders compete with classical baselines on qLDPC-style parity-check problems?
- Where do qLDPC constructions become attractive relative to surface-code-style overhead?

Current benchmark takeaway:

- repetition decoding is the best baseline on the simple bit-flip task
- projected PyMatching is the strongest non-trivial qLDPC decoder in the current runs
- Dense neural decoding is the fastest AI decoder in the current configuration
- the pipeline generates confidence intervals, significance tests, threshold sweeps, and paper-ready figures automatically

## LinkedIn Summary

I built a reproducible quantum error-correction research pipeline in Python that benchmarks repetition codes, surface codes, qLDPC codes, and AI-based decoders under controlled noise. The project integrates Stim, PyMatching, NumPy, SciPy, PyTorch, and Matplotlib to compare logical error rate, decoding speed, qubit efficiency, and statistical significance across multiple code families.

The system produces publication-ready outputs, including benchmark tables, threshold plots, significance tests, and an arXiv-style paper draft. In the current benchmark regime, projected PyMatching is the strongest non-trivial qLDPC decoder, while Dense neural decoding is the fastest AI option.

## One-Line Portfolio Version

Reproducible quantum error-correction benchmark suite comparing repetition, surface, and qLDPC codes with classical and AI decoders under real simulated noise.
