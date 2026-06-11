from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .noise_model import NoiseModel


@dataclass
class RepetitionCodeResult:
    distance: int
    physical_error_rate: float
    logical_error_rate: float


class RepetitionCode:
    """Classical repetition code used as the baseline for bit-flip protection."""

    def __init__(self, distance: int):
        if distance % 2 == 0:
            raise ValueError("distance must be odd so majority vote is well-defined")
        if distance < 3:
            raise ValueError("distance must be >= 3")
        self.distance = distance

    @staticmethod
    def majority_vote(bits: np.ndarray) -> int:
        ones = int(bits.sum())
        return 1 if ones > bits.size // 2 else 0

    def decode(self, noisy_bits: np.ndarray) -> int:
        return self.majority_vote(noisy_bits)

    def run_monte_carlo(
        self,
        noise: NoiseModel,
        shots: int,
        seed: int = 1234,
        logical_state: int = 0,
    ) -> RepetitionCodeResult:
        if logical_state not in (0, 1):
            raise ValueError("logical_state must be 0 or 1")

        rng = np.random.default_rng(seed)
        logical_failures = 0

        for _ in range(shots):
            encoded = np.full(self.distance, logical_state, dtype=np.uint8)
            errors = noise.sample_bit_flip_errors(self.distance, rng)
            noisy = encoded ^ errors
            decoded = self.decode(noisy)
            logical_failures += int(decoded != logical_state)

        return RepetitionCodeResult(
            distance=self.distance,
            physical_error_rate=noise.p_bit_flip,
            logical_error_rate=logical_failures / shots,
        )


def sweep_repetition_distances(
    distances: List[int],
    physical_ps: List[float],
    shots: int,
    seed: int = 1234,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for d in distances:
        code = RepetitionCode(d)
        for p in physical_ps:
            result = code.run_monte_carlo(NoiseModel(p_bit_flip=p), shots=shots, seed=seed + d)
            rows.append(
                {
                    "code": "repetition",
                    "distance": d,
                    "physical_error_rate": p,
                    "logical_error_rate": result.logical_error_rate,
                    "qubit_count": d,
                    "k": 1,
                    "rate": 1.0 / d,
                }
            )
    return rows
