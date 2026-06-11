from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


NoiseType = Literal["bit_flip", "depolarizing"]


@dataclass
class NoiseModel:
    """Simple physically motivated noise model for Monte Carlo simulations."""

    p_bit_flip: float = 0.01
    p_depolarizing: float = 0.01
    p_measurement_flip: float = 0.0

    def validate(self) -> None:
        for name, value in {
            "p_bit_flip": self.p_bit_flip,
            "p_depolarizing": self.p_depolarizing,
            "p_measurement_flip": self.p_measurement_flip,
        }.items():
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    def sample_bit_flip_errors(self, n: int, rng: np.random.Generator) -> np.ndarray:
        self.validate()
        return (rng.random(n) < self.p_bit_flip).astype(np.uint8)

    def sample_depolarizing_pauli_errors(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Return pauli labels encoded as 0=I, 1=X, 2=Y, 3=Z."""
        self.validate()
        e = np.zeros(n, dtype=np.uint8)
        trigger = rng.random(n) < self.p_depolarizing
        paulis = rng.integers(1, 4, size=n, endpoint=False)
        e[trigger] = paulis[trigger]
        return e

    def apply_measurement_noise(self, syndrome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.p_measurement_flip == 0.0:
            return syndrome.copy()
        flips = (rng.random(syndrome.size) < self.p_measurement_flip).astype(np.uint8)
        return syndrome ^ flips
