# Quantum QEC Project: qLDPC + AI Decoding Against Quantum Noise

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Stim](https://img.shields.io/badge/Stim-quantum%20simulation-7f5af0.svg)](https://github.com/quantumlib/Stim)
[![PyMatching](https://img.shields.io/badge/PyMatching-decoding-0ea5e9.svg)](https://github.com/oscarhiggott/PyMatching)
[![PyTorch](https://img.shields.io/badge/PyTorch-AI%20decoder-ee4c2c.svg)](https://pytorch.org/)

## Top Findings

| Area | Best Current Result | Why It Matters |
|---|---|---|
| Baseline accuracy | repetition_majority = 1.0000 | Confirms the benchmark framework is behaving correctly on the simplest channel |
| qLDPC decoder | projected PyMatching = 0.6988 | Strongest non-trivial qLDPC-oriented decoder in current runs |
| AI speed | dense_nn = 2.38 us/sample | Fastest AI decoder in the current configuration |
| Statistical rigor | CI + significance + threshold sweeps | Makes the project suitable for research presentation |
| Release readiness | one-click benchmark + package | Supports reproducible sharing and portfolio use |

## Impact At a Glance

This repository is a reproducible research platform for comparing quantum error-correction codes and decoders under matched noise settings. It directly helps you answer whether qLDPC codes, classical decoders, or AI decoders provide the best tradeoff between logical protection, decoding speed, and qubit overhead.

Current benchmark takeaway:

- repetition decoding is the strongest baseline on the simple bit-flip task
- projected PyMatching is the strongest non-trivial qLDPC-oriented decoder in current runs
- Dense neural decoding is the fastest AI option in the current configuration
- the full pipeline outputs significance tests, threshold sweeps, and paper-ready artifacts automatically

If you want a concise project-level summary, see [docs/IMPACT_BRIEF.md](docs/IMPACT_BRIEF.md).
For a landing-page style overview, see [docs/LANDING_PAGE.md](docs/LANDING_PAGE.md).

## Executive Summary

This project is a reproducible quantum error-correction benchmark suite built to compare repetition codes, surface codes, and qLDPC families against classical and AI decoders under simulated noise. It produces research-grade evidence on logical accuracy, decoder latency, confidence intervals, significance tests, and threshold behavior.

For a polished GitHub/LinkedIn-ready description, see [docs/PROJECT_DESCRIPTION.md](docs/PROJECT_DESCRIPTION.md).

## Problem Statement: The Quantum Noise Crisis

Quantum computation is limited by noise: gate errors, decoherence, and measurement faults rapidly destroy fragile quantum states. Without scalable Quantum Error Correction (QEC), fault-tolerant quantum computing remains out of reach.

This project builds a full simulation and benchmarking pipeline to test whether **qLDPC-inspired coding + AI decoding** can improve over traditional decoding approaches and provide higher qubit efficiency than common baselines.

## Why This Matters Globally

- Useful quantum computers could transform drug discovery, materials science, logistics, optimization, and cryptography.
- The practical bottleneck is not algorithm design alone, but *error suppression at scale*.
- Improving QEC directly reduces hardware overhead and cost, accelerating real-world deployment of quantum systems.

## Research Objective

1. Implement and benchmark three QEC families:
   1. Repetition code (baseline)
   2. Surface code with Stim + MWPM (industry standard)
   3. qLDPC-inspired sparse CSS code (advanced)
2. Build and compare decoders:
   1. Classical decoders (majority vote, bit-flip iterative, MWPM via PyMatching)
   2. AI decoders (Dense NN and lightweight graph-based neural decoder)
   3. Hybrid decoder (AI first pass + classical residual correction)
3. Evaluate improvements in:
   1. Logical error rate
   2. Qubit efficiency (rate)
   3. Decoding speed

## Key Concepts

### Stabilizers
A stabilizer is an operator that defines the protected code space. Valid code states are +1 eigenstates of all stabilizers.

### Syndromes
A syndrome is the outcome of parity-check style stabilizer measurements. Syndromes indicate *where* an error likely happened, without directly measuring and collapsing logical information.

### Logical vs Physical Qubits
- Physical qubits: hardware qubits that experience noise.
- Logical qubits: encoded qubits protected by many physical qubits.
- QEC overhead is often summarized by code rate $R = k/n$ where $k$ is logical qubits and $n$ physical qubits.

## Project Structure

```text
quantum-qec-project/
├── data/
├── models/
├── src/
│   ├── repetition_code.py
│   ├── surface_code.py
│   ├── qldpc_code.py
│   ├── noise_model.py
│   ├── classical_decoder.py
│   ├── ai_decoder.py
│   └── evaluation.py
├── notebooks/
├── results/
├── README.md
└── requirements.txt
```

## Methodology

### Phase 1: Repetition Code Baseline
- Simulates bit-flip channel.
- Uses majority-vote decoding.
- Measures logical error as a function of distance and physical error probability.

### Phase 2: Surface Code Industry Baseline
- Uses Stim generated rotated-memory surface-code circuits.
- Uses PyMatching MWPM decoding from detector error model.
- Measures logical error rates and decoder speed.

### Phase 3: qLDPC-Inspired Sparse CSS Code
- Builds sparse binary parity-check matrices $(H_X, H_Z)$.
- Includes hypergraph-product (HGP) qLDPC construction for stronger research baselines.
- Includes lifted-product style qLDPC construction for advanced comparative studies.
- Uses iterative bit-flip decoding on X-error syndromes.
- Reports code rate and logical error under Monte Carlo noise.

### Phase 4: AI Decoder
- Dataset: syndrome-to-error mapping generated via real simulation.
- Models:
  - Dense neural decoder
  - Lightweight graph-based neural decoder (message passing over parity graph)
- Trains with BCE objective and reports exact/bitwise accuracy.

### Phase 5: Benchmarking and Hybrid Strategy
- Classical vs AI vs hybrid decoders are compared on the same qLDPC task.
- Hybrid method: AI proposal then classical residual syndrome correction.
- Includes a PyMatching comparison baseline; for non-graphlike qLDPC checks, a documented graphlike projection is used for compatibility.

## Noise Models Included

- Bit-flip noise
- Depolarizing Pauli noise
- Optional measurement flip noise on syndrome bits

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducible Execution

Run commands from inside the `quantum-qec-project` folder.

### Minimal smoke run

```bash
python -m src.evaluation --tiny
```

### Quick validation run

```bash
python -m src.evaluation --fast
```

### Full research run

```bash
python -m src.evaluation --qldpc-family mixed --ci-seeds 5
```

### One-command PowerShell workflow

```powershell
./scripts/run_full_research.ps1 -Mode fast -QldpcFamily mixed -CiSeeds 3
```

```powershell
# heavier sweep with denser physical error grid
./scripts/run_full_research.ps1 -Mode fast -QldpcFamily mixed -CiSeeds 5 -DenseGrid
```

```powershell
# one-click benchmark + package + release tag file
./scripts/run_benchmark_and_release.ps1 -Mode fast -QldpcFamily mixed -CiSeeds 5 -DenseGrid
```

### Extra controls

```bash
# qLDPC family: toy | hgp | mixed
python -m src.evaluation --qldpc-family hgp

# lifted-product family
python -m src.evaluation --qldpc-family lifted

# confidence intervals from repeated seeds
python -m src.evaluation --fast --ci-seeds 3

# denser physical error-rate grid
python -m src.evaluation --fast --ci-seeds 5 --dense-grid
```

## Outputs Generated

The pipeline writes the following artifacts to `results/` and `models/`:

- Graphs:
  - `error_rate_vs_qubits.png`
  - `logical_vs_physical.png`
  - `decoder_accuracy_comparison.png`
  - `decoder_speed_vs_accuracy.png`
- Tables:
  - `summary_table.md`
  - `code_comparison.csv`
  - `decoder_comparison.csv`
  - `decoder_comparison_raw.csv`
  - `decoder_significance.csv`
  - `decoder_significance.md`
  - `ai_threshold_sweep.csv`
  - `pseudo_thresholds.csv`
- Auto-written conclusion:
  - `final_conclusion.md`
  - `arxiv_results_draft.md`
- Metrics:
  - `metrics.json`
- AI diagnostics:
  - `ai_threshold_sweep.png`
- Trained models:
  - `models/dense_decoder.pt`
  - `models/gnn_decoder.pt`
- Datasets:
  - `data/qldpc_x_train.npy`, `data/qldpc_y_train.npy`
  - `data/qldpc_x_test.npy`, `data/qldpc_y_test.npy`

## Interpreting Results

Use the final metrics and plots to test your hypothesis:

1. Does AI lower logical failure or improve decoding fidelity?
2. Does qLDPC improve qubit efficiency compared with surface-code-style overhead?
3. Is hybrid decoding a practical path to faster or more accurate correction?

The key comparison is between classical exact decoding accuracy and AI/hybrid exact decoding accuracy under equal physical noise levels.

## Scientific Validity Notes

- No synthetic hand-crafted labels are used; all training labels come from simulated noise processes.
- No paid tools are required.
- Experiments are reproducible through fixed random seeds.
- Results remain simulation-based (not hardware-validated), suitable for pre-hardware research studies.

## Publishable Extensions (Future Work)

1. Replace toy qLDPC generator with published hypergraph-product or lifted-product qLDPC constructions.
2. Add circuit-level and biased noise, leakage noise, and temporal correlations.
3. Evaluate true logical operators and degeneracy-aware loss functions.
4. Scale graph models with sparse GPU kernels and uncertainty-aware decoding.
5. Add threshold estimation and finite-size scaling for arXiv-level rigor.

## Internship / Research Positioning

This repository demonstrates:

- End-to-end QEC simulation engineering
- Industry-standard baseline integration (Stim + PyMatching)
- AI-for-quantum decoding research execution
- Reproducible benchmarking and scientific reporting

It is designed as a strong base for research internships, graduate applications, and preprint-ready follow-up work.

## Manuscript Draft

- Publication-style Results and Discussion draft:
  - `docs/RESULTS_AND_DISCUSSION.md`
- arXiv-ready LaTeX paper draft:
  - `docs/arxiv/paper.tex`
- Title and abstract variants:
  - `docs/arxiv/TITLE_AND_ABSTRACT_VARIANTS.md`

## Release Packaging

```powershell
./scripts/package_release.ps1
```

- Release checklist:
  - `release/RELEASE_CHECKLIST.md`
- One-click benchmark and release script:
  - `scripts/run_benchmark_and_release.ps1`
