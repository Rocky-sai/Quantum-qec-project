from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pymatching
import stim


@dataclass
class SurfaceCodeResult:
    distance: int
    rounds: int
    physical_error_rate: float
    logical_error_rate: float
    decode_time_seconds: float


class SurfaceCodeSimulator:
    """Stim-based rotated surface code memory experiment with MWPM decoding."""

    def __init__(self, distance: int, rounds: int | None = None):
        if distance < 3:
            raise ValueError("distance must be >= 3")
        self.distance = distance
        self.rounds = rounds if rounds is not None else distance

    def _build_circuit(self, p: float, basis: str = "x") -> stim.Circuit:
        task = f"surface_code:rotated_memory_{basis.lower()}"
        return stim.Circuit.generated(
            task,
            distance=self.distance,
            rounds=self.rounds,
            after_clifford_depolarization=p,
            before_round_data_depolarization=p,
            before_measure_flip_probability=p,
            after_reset_flip_probability=p,
        )

    def run(
        self,
        physical_error_rate: float,
        shots: int = 10_000,
        seed: int = 1234,
        basis: str = "x",
    ) -> SurfaceCodeResult:
        circuit = self._build_circuit(physical_error_rate, basis=basis)
        dem = circuit.detector_error_model(decompose_errors=True)
        matching = pymatching.Matching.from_detector_error_model(dem)

        sampler = circuit.compile_detector_sampler(seed=seed)
        dets, obs = sampler.sample(shots=shots, separate_observables=True)

        t0 = time.perf_counter()
        if hasattr(matching, "decode_batch"):
            predicted = matching.decode_batch(dets)
        else:
            predicted = np.array([matching.decode(s) for s in dets], dtype=np.uint8)
        elapsed = time.perf_counter() - t0

        predicted = np.atleast_2d(predicted)
        obs = np.atleast_2d(obs)

        failures = np.any(predicted != obs, axis=1)
        logical_error_rate = float(np.mean(failures))

        return SurfaceCodeResult(
            distance=self.distance,
            rounds=self.rounds,
            physical_error_rate=physical_error_rate,
            logical_error_rate=logical_error_rate,
            decode_time_seconds=elapsed,
        )


def sweep_surface_code(
    distances: List[int],
    physical_ps: List[float],
    shots: int = 5_000,
    seed: int = 1234,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for d in distances:
        sim = SurfaceCodeSimulator(distance=d)
        for p in physical_ps:
            res = sim.run(physical_error_rate=p, shots=shots, seed=seed + d)
            rows.append(
                {
                    "code": "surface",
                    "distance": d,
                    "physical_error_rate": p,
                    "logical_error_rate": res.logical_error_rate,
                    "decode_time_seconds": res.decode_time_seconds,
                    "qubit_count": d * d,
                    "k": 1,
                    "rate": 1.0 / (d * d),
                }
            )
    return rows
