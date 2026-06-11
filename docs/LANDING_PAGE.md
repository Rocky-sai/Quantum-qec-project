# Quantum QEC Project Landing Page

## One-Sentence Pitch

A reproducible quantum error-correction benchmark suite that compares repetition, surface, and qLDPC codes with classical and AI decoders under controlled simulated noise.

## Why It Matters

Quantum computing is held back by noise, and the cost of fault tolerance is dominated by how much hardware overhead and decoder complexity are required to correct errors reliably. This project focuses on the research bottleneck that matters most: whether better codes and better decoders can reduce logical error rates without exploding qubit cost or decoding latency.

## What It Does

- simulates bit-flip, depolarizing, and measurement noise
- benchmarks repetition, surface, toy qLDPC, hypergraph-product qLDPC, and lifted-product qLDPC families
- compares majority vote, PyMatching, iterative bit-flip, dense neural, graph neural, and hybrid decoders
- reports accuracy, latency, confidence intervals, significance tests, threshold sweeps, and pseudo-threshold estimates
- generates publication-ready figures, tables, and manuscript drafts automatically

## Current High-Impact Takeaway

- repetition is the strongest baseline on the simplest channel
- projected PyMatching is the strongest non-trivial qLDPC-oriented decoder in current runs
- Dense neural decoding is the fastest AI decoder in the current configuration
- AI and hybrid methods are competitive in speed and provide useful operating-point tuning, but classical baselines still lead on exact accuracy in the current benchmark regime

## Best Use Cases

- research internship portfolio
- arXiv preprint foundation
- benchmark framework for new qLDPC constructions
- decoder research and ablation studies
- reproducible educational demo for quantum error correction

## One-Click Workflow

- run benchmarks: `scripts/run_full_research.ps1`
- package release: `scripts/package_release.ps1`
- full benchmark + release: `scripts/run_benchmark_and_release.ps1`

## Output Artifacts

- plots under `results/`
- tables under `results/`
- trained models under `models/`
- datasets under `data/`
- paper draft under `docs/arxiv/`
- impact brief under `docs/IMPACT_BRIEF.md`
