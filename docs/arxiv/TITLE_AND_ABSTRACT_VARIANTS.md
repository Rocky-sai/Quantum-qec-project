# Title and Abstract Variants

## Title Variants

1. qLDPC and AI Decoding for Quantum Error Correction: A Reproducible Benchmark Against Surface-Code Baselines
2. Towards Efficient Fault Tolerance: Benchmarking qLDPC Codes with Classical and Neural Decoders
3. Reproducible QEC at Scale: Surface-Code Baselines, qLDPC Families, and AI Decoder Tradeoffs

## Abstract Variant A (Conservative)

Quantum noise remains a core obstacle to scalable fault-tolerant quantum computing. We present a reproducible simulation framework that compares repetition codes, Stim-based surface codes, and qLDPC families (toy, hypergraph-product, and lifted-product style) under matched noise settings. We benchmark classical and AI-based decoders using exact-accuracy, syndrome-consistency, latency, confidence intervals, and permutation-based significance tests. In the current benchmark regime, projected PyMatching provides the strongest non-trivial qLDPC decoding baseline, while Dense and graph neural decoders offer competitive speed-accuracy tradeoffs and threshold tunability. The framework includes pseudo-threshold estimation and end-to-end artifact generation, enabling preprint-grade iterative research.

## Abstract Variant B (Ambitious)

We develop an end-to-end, statistically grounded benchmark suite for quantum error correction that unifies surface-code baselines with multiple qLDPC constructions and AI-based decoding. The pipeline integrates Stim, PyMatching, neural syndrome decoders, hybrid correction, pseudo-threshold estimation, and permutation significance analysis in a fully reproducible workflow. Across mixed-family qLDPC experiments, projected PyMatching currently leads non-trivial exact-decoding performance, while neural models demonstrate strong deployment potential through favorable decoding latency and threshold-sensitive operating regimes. This repository provides publication-ready figures, tables, and manuscript scaffolding for rapid transition from engineering prototype to arXiv submission.

## Abstract Variant C (Applications Focus)

Achieving practical quantum advantage depends on suppressing physical noise with scalable error correction. We introduce a reproducible QEC benchmark pipeline that evaluates repetition, surface-code, and qLDPC families with classical and AI decoders under shared simulation assumptions. The framework reports decoder accuracy, speed, uncertainty estimates, statistical significance, and pseudo-threshold behavior, producing publication-ready artifacts automatically. Results indicate robust classical performance for projected PyMatching on qLDPC tasks while highlighting operating regimes where neural decoders provide attractive speed-accuracy tradeoffs, informing next-step research for hardware-constrained quantum systems.
