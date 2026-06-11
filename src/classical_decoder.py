from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pymatching

from .qldpc_code import QLDPCCode


@dataclass
class DecoderBenchmark:
    decoder: str
    accuracy: float
    avg_decode_time_us: float


def majority_vote_decode(batch_noisy_bits: np.ndarray) -> np.ndarray:
    ones = batch_noisy_bits.sum(axis=1)
    return (ones > (batch_noisy_bits.shape[1] // 2)).astype(np.uint8)


def pymatching_decode_batch(matching: pymatching.Matching, syndromes: np.ndarray) -> np.ndarray:
    if hasattr(matching, "decode_batch"):
        return np.asarray(matching.decode_batch(syndromes), dtype=np.uint8)
    return np.asarray([matching.decode(s) for s in syndromes], dtype=np.uint8)


def benchmark_qldpc_bitflip_decoder(
    code: QLDPCCode,
    p: float,
    shots: int = 2000,
    seed: int = 1234,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    total_time = 0.0
    correct = 0

    for _ in range(shots):
        err = (rng.random(code.n) < p).astype(np.uint8)
        syn = (code.hx @ err) % 2

        t0 = time.perf_counter()
        est = code.decode_bit_flip(syn)
        total_time += time.perf_counter() - t0

        correct += int(np.array_equal(est, err))

    return {
        "decoder": "qldpc_bitflip",
        "accuracy": correct / shots,
        "avg_decode_time_us": (total_time / shots) * 1e6,
    }


def _build_pymatching_from_hx(hx: np.ndarray) -> pymatching.Matching:
    if hasattr(pymatching.Matching, "from_check_matrix"):
        return pymatching.Matching.from_check_matrix(hx)
    return pymatching.Matching(hx)


def _project_to_graphlike(hx: np.ndarray) -> np.ndarray:
    """Project a hypergraph parity-check matrix to a graphlike approximation.

    PyMatching requires each column to participate in at most 2 checks.
    """
    proj = np.zeros_like(hx, dtype=np.uint8)
    for j in range(hx.shape[1]):
        rows = np.where(hx[:, j] == 1)[0]
        if rows.size <= 2:
            proj[rows, j] = 1
        elif rows.size > 2:
            proj[rows[:2], j] = 1
    return proj


def benchmark_qldpc_pymatching_decoder(
    code: QLDPCCode,
    p: float,
    shots: int = 2000,
    seed: int = 1234,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    decoder_name = "qldpc_pymatching"
    hx_for_matching = code.hx
    try:
        matching = _build_pymatching_from_hx(hx_for_matching)
    except ValueError:
        hx_for_matching = _project_to_graphlike(code.hx)
        matching = _build_pymatching_from_hx(hx_for_matching)
        decoder_name = "qldpc_pymatching_projected"

    errors = (rng.random((shots, code.n)) < p).astype(np.uint8)
    syndromes = (errors @ code.hx.T) % 2

    t0 = time.perf_counter()
    decoded = pymatching_decode_batch(matching, syndromes)
    elapsed = time.perf_counter() - t0

    decoded = np.asarray(decoded, dtype=np.uint8)
    if decoded.ndim == 1:
        decoded = decoded.reshape(shots, 1)

    n_cols = min(decoded.shape[1], code.n)
    correct = np.mean(np.all(decoded[:, :n_cols] == errors[:, :n_cols], axis=1))

    # Syndrome consistency is a more robust metric when multiple error patterns are equivalent.
    residual = (decoded[:, :n_cols] ^ errors[:, :n_cols])
    residual_syn = (residual @ code.hx[:, :n_cols].T) % 2
    syndrome_consistency = float(np.mean(np.all(residual_syn == 0, axis=1)))

    return {
        "decoder": decoder_name,
        "accuracy": float(correct),
        "syndrome_consistency": syndrome_consistency,
        "avg_decode_time_us": (elapsed / shots) * 1e6,
    }


def benchmark_repetition_majority(
    distance: int,
    p: float,
    shots: int = 5000,
    seed: int = 1234,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    logical = np.zeros((shots, distance), dtype=np.uint8)
    noise = (rng.random((shots, distance)) < p).astype(np.uint8)
    noisy = logical ^ noise

    t0 = time.perf_counter()
    decoded = majority_vote_decode(noisy)
    elapsed = time.perf_counter() - t0

    accuracy = float(np.mean(decoded == 0))
    return {
        "decoder": "repetition_majority",
        "accuracy": accuracy,
        "avg_decode_time_us": (elapsed / shots) * 1e6,
    }


def summarize_decoder_benchmarks(rows: List[Dict[str, float]]) -> List[DecoderBenchmark]:
    return [
        DecoderBenchmark(
            decoder=r["decoder"],
            accuracy=float(r["accuracy"]),
            avg_decode_time_us=float(r["avg_decode_time_us"]),
        )
        for r in rows
    ]
