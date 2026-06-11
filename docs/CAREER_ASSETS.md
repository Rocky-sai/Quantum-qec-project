# Career Assets

## Resume Bullets

- Built a reproducible quantum error-correction benchmark suite in Python using Stim, PyMatching, NumPy, SciPy, PyTorch, and Matplotlib.
- Implemented and compared repetition, surface, toy qLDPC, hypergraph-product, and lifted-product style code families under simulated noise.
- Developed classical, neural, and hybrid decoders and benchmarked them by exact accuracy, decode latency, confidence intervals, and significance tests.
- Generated publication-ready figures, tables, pseudo-threshold estimates, threshold sweeps, and manuscript drafts for research presentation.
- Created one-click benchmark and release workflows to support reproducible research and portfolio sharing.

## LinkedIn Post Draft

I recently built a reproducible quantum error-correction research pipeline in Python that benchmarks repetition codes, Stim-based surface codes, and qLDPC families against classical and AI decoders under controlled noise.

The system measures exact accuracy, decoding latency, confidence intervals, significance tests, threshold sweeps, and pseudo-threshold signals, then automatically generates publication-ready figures and manuscript drafts.

My current benchmark takeaway is that projected PyMatching is the strongest non-trivial qLDPC-oriented decoder in the tested regime, Dense neural decoding is the fastest AI option, and AI/hybrid methods are competitive in speed but do not yet beat the best classical baseline on exact accuracy.

This project is useful as a research portfolio piece, internship artifact, and foundation for an arXiv-style paper.

## Interview Talking Points

- Why qLDPC codes are attractive: they promise lower qubit overhead than surface-code-style approaches.
- Why decoder choice matters: logical performance depends heavily on how well syndromes are mapped back to corrections.
- Why this project is valuable: it combines simulation, decoder engineering, statistical validation, and reproducibility in one workflow.
