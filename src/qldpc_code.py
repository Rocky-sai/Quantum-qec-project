from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def gf2_rank(a: np.ndarray) -> int:
    """Compute rank over GF(2) using Gaussian elimination."""
    mat = (a.copy() % 2).astype(np.uint8)
    rows, cols = mat.shape
    rank = 0
    pivot_col = 0

    while rank < rows and pivot_col < cols:
        pivot = None
        for r in range(rank, rows):
            if mat[r, pivot_col] == 1:
                pivot = r
                break

        if pivot is None:
            pivot_col += 1
            continue

        if pivot != rank:
            mat[[rank, pivot]] = mat[[pivot, rank]]

        for r in range(rows):
            if r != rank and mat[r, pivot_col] == 1:
                mat[r, :] ^= mat[rank, :]

        rank += 1
        pivot_col += 1

    return rank


def random_sparse_binary_matrix(
    m: int,
    n: int,
    row_weight: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if not (1 <= row_weight <= n):
        raise ValueError("row_weight must satisfy 1 <= row_weight <= n")

    mat = np.zeros((m, n), dtype=np.uint8)
    for i in range(m):
        cols = rng.choice(n, size=row_weight, replace=False)
        mat[i, cols] = 1

    zero_cols = np.where(mat.sum(axis=0) == 0)[0]
    for c in zero_cols:
        r = int(rng.integers(0, m))
        mat[r, c] = 1

    return mat


def circulant_permutation(size: int, shift: int) -> np.ndarray:
    eye = np.eye(size, dtype=np.uint8)
    return np.roll(eye, shift=shift % size, axis=1).astype(np.uint8)


def random_lift_parity_check(base_h: np.ndarray, lift_size: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly lift a base parity-check matrix using circulant permutation blocks."""
    base = np.asarray(base_h % 2, dtype=np.uint8)
    if base.ndim != 2:
        raise ValueError("base_h must be a rank-2 matrix")
    if lift_size <= 0:
        raise ValueError("lift_size must be positive")

    m, n = base.shape
    lifted = np.zeros((m * lift_size, n * lift_size), dtype=np.uint8)

    for i in range(m):
        for j in range(n):
            if base[i, j] == 0:
                continue
            shift = int(rng.integers(0, lift_size))
            block = circulant_permutation(lift_size, shift)
            r0 = i * lift_size
            c0 = j * lift_size
            lifted[r0 : r0 + lift_size, c0 : c0 + lift_size] = block

    return lifted


@dataclass
class QLDPCResult:
    n: int
    mx: int
    mz: int
    k: int
    physical_error_rate: float
    logical_error_rate: float


class QLDPCCode:
    """Toy qLDPC-inspired CSS construction for X-error decoding experiments.

    This is a research prototype with sparse parity-check matrices and iterative
    bit-flip decoding, suitable for benchmark-style comparisons.
    """

    def __init__(
        self,
        n: int,
        mx: int,
        mz: int,
        row_weight_x: int = 4,
        row_weight_z: int = 4,
        seed: int = 1234,
    ):
        if n <= 0 or mx <= 0 or mz <= 0:
            raise ValueError("n, mx, mz must be positive")

        self.n = n
        self.mx = mx
        self.mz = mz
        self.rng = np.random.default_rng(seed)

        self.hx = random_sparse_binary_matrix(mx, n, row_weight_x, self.rng)
        self.hz = random_sparse_binary_matrix(mz, n, row_weight_z, self.rng)

        self.k = max(1, n - gf2_rank(self.hx) - gf2_rank(self.hz))

        # Adjacency lists speed up iterative decoding.
        self.check_to_var = [np.where(self.hx[i] == 1)[0] for i in range(mx)]
        self.var_to_check = [np.where(self.hx[:, j] == 1)[0] for j in range(n)]

    @classmethod
    def from_parity_checks(
        cls,
        hx: np.ndarray,
        hz: np.ndarray,
        seed: int = 1234,
    ) -> "QLDPCCode":
        hx_u8 = np.asarray(hx % 2, dtype=np.uint8)
        hz_u8 = np.asarray(hz % 2, dtype=np.uint8)
        if hx_u8.ndim != 2 or hz_u8.ndim != 2:
            raise ValueError("hx and hz must be rank-2 binary matrices")
        if hx_u8.shape[1] != hz_u8.shape[1]:
            raise ValueError("hx and hz must have the same number of columns")

        obj = cls.__new__(cls)
        obj.n = int(hx_u8.shape[1])
        obj.mx = int(hx_u8.shape[0])
        obj.mz = int(hz_u8.shape[0])
        obj.rng = np.random.default_rng(seed)
        obj.hx = hx_u8
        obj.hz = hz_u8
        obj.k = max(1, obj.n - gf2_rank(obj.hx) - gf2_rank(obj.hz))
        obj.check_to_var = [np.where(obj.hx[i] == 1)[0] for i in range(obj.mx)]
        obj.var_to_check = [np.where(obj.hx[:, j] == 1)[0] for j in range(obj.n)]
        return obj

    @classmethod
    def from_hypergraph_product(
        cls,
        h1: np.ndarray,
        h2: np.ndarray,
        seed: int = 1234,
    ) -> "QLDPCCode":
        """Build a CSS-style qLDPC code via hypergraph-product construction."""
        h1 = np.asarray(h1 % 2, dtype=np.uint8)
        h2 = np.asarray(h2 % 2, dtype=np.uint8)
        if h1.ndim != 2 or h2.ndim != 2:
            raise ValueError("h1 and h2 must be rank-2 binary matrices")

        r1, n1 = h1.shape
        r2, n2 = h2.shape

        hx_left = np.kron(h1, np.eye(n2, dtype=np.uint8)) % 2
        hx_right = np.kron(np.eye(r1, dtype=np.uint8), h2.T) % 2
        hz_left = np.kron(np.eye(n1, dtype=np.uint8), h2) % 2
        hz_right = np.kron(h1.T, np.eye(r2, dtype=np.uint8)) % 2

        hx = np.concatenate([hx_left, hx_right], axis=1).astype(np.uint8)
        hz = np.concatenate([hz_left, hz_right], axis=1).astype(np.uint8)
        return cls.from_parity_checks(hx=hx, hz=hz, seed=seed)

    @classmethod
    def from_lifted_product(
        cls,
        base_h1: np.ndarray,
        base_h2: np.ndarray,
        lift_size: int,
        seed: int = 1234,
    ) -> "QLDPCCode":
        """Lifted-product style qLDPC via random circulant lifts + HGP construction."""
        rng = np.random.default_rng(seed)
        h1_lift = random_lift_parity_check(base_h1, lift_size=lift_size, rng=rng)
        h2_lift = random_lift_parity_check(base_h2, lift_size=lift_size, rng=rng)
        return cls.from_hypergraph_product(h1=h1_lift, h2=h2_lift, seed=seed)

    def sample_x_errors(self, p: float, shots: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return (rng.random((shots, self.n)) < p).astype(np.uint8)

    def syndrome_x(self, errors: np.ndarray) -> np.ndarray:
        return (errors @ self.hx.T) % 2

    def decode_bit_flip(
        self,
        syndrome: np.ndarray,
        max_iters: int = 30,
        threshold: float = 0.5,
    ) -> np.ndarray:
        est = np.zeros(self.n, dtype=np.uint8)
        syn = syndrome.copy().astype(np.uint8)

        for _ in range(max_iters):
            if np.all(syn == 0):
                break

            unsat_counts = np.zeros(self.n, dtype=np.float32)
            deg = np.zeros(self.n, dtype=np.float32)

            for c_idx, vars_for_check in enumerate(self.check_to_var):
                if vars_for_check.size == 0:
                    continue
                deg[vars_for_check] += 1.0
                if syn[c_idx] == 1:
                    unsat_counts[vars_for_check] += 1.0

            ratio = np.divide(
                unsat_counts,
                np.maximum(deg, 1.0),
                out=np.zeros_like(unsat_counts),
                where=deg > 0,
            )

            flips = ratio > threshold
            if not np.any(flips):
                break

            est[flips] ^= 1
            syn = (syndrome ^ ((self.hx[:, flips].sum(axis=1) % 2).astype(np.uint8)))

        return est

    def generate_dataset(
        self,
        p: float,
        shots: int,
        seed: int = 1234,
    ) -> Tuple[np.ndarray, np.ndarray]:
        errors = self.sample_x_errors(p=p, shots=shots, seed=seed)
        syndromes = self.syndrome_x(errors)
        return syndromes.astype(np.float32), errors.astype(np.float32)

    def run_monte_carlo(self, p: float, shots: int = 5000, seed: int = 1234) -> QLDPCResult:
        rng = np.random.default_rng(seed)
        failures = 0

        for _ in range(shots):
            e = (rng.random(self.n) < p).astype(np.uint8)
            s = (self.hx @ e) % 2
            est = self.decode_bit_flip(s)
            residual = e ^ est
            failures += int(np.any(residual))

        return QLDPCResult(
            n=self.n,
            mx=self.mx,
            mz=self.mz,
            k=self.k,
            physical_error_rate=p,
            logical_error_rate=failures / shots,
        )


def sweep_qldpc(
    configs: List[Dict[str, object]],
    physical_ps: List[float],
    shots: int = 5000,
    seed: int = 1234,
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for cfg in configs:
        family = str(cfg.get("family", "toy")).lower()
        if family == "hgp":
            h1 = np.asarray(cfg["h1"], dtype=np.uint8)
            h2 = np.asarray(cfg["h2"], dtype=np.uint8)
            code = QLDPCCode.from_hypergraph_product(h1=h1, h2=h2, seed=seed)
        elif family == "lifted":
            base_h1 = np.asarray(cfg["base_h1"], dtype=np.uint8)
            base_h2 = np.asarray(cfg["base_h2"], dtype=np.uint8)
            lift_size = int(cfg["lift_size"])
            code = QLDPCCode.from_lifted_product(base_h1=base_h1, base_h2=base_h2, lift_size=lift_size, seed=seed)
        else:
            toy_cfg = {
                "n": int(cfg["n"]),
                "mx": int(cfg["mx"]),
                "mz": int(cfg["mz"]),
                "row_weight_x": int(cfg.get("row_weight_x", 4)),
                "row_weight_z": int(cfg.get("row_weight_z", 4)),
            }
            code = QLDPCCode(**toy_cfg, seed=seed)
        for p in physical_ps:
            res = code.run_monte_carlo(p=p, shots=shots, seed=seed + int(1000 * p))
            rows.append(
                {
                    "code": "qldpc",
                    "qldpc_family": family,
                    "distance": 0,
                    "n": res.n,
                    "k": res.k,
                    "rate": res.k / res.n,
                    "physical_error_rate": p,
                    "logical_error_rate": res.logical_error_rate,
                    "qubit_count": res.n,
                }
            )
    return rows
