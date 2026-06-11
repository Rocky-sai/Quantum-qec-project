from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .qldpc_code import QLDPCCode


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DenseDecoder(nn.Module):
    def __init__(self, syndrome_dim: int, n_qubits: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(syndrome_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_qubits),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleGraphDecoder(nn.Module):
    """A lightweight syndrome-to-qubit graph model without external GNN deps."""

    def __init__(self, h_matrix: np.ndarray, hidden: int = 128, rounds: int = 2):
        super().__init__()
        self.h = torch.tensor(h_matrix.astype(np.float32))
        self.rounds = rounds

        checks, qubits = h_matrix.shape
        self.check_embed = nn.Linear(1, hidden)
        self.qubit_embed = nn.Linear(1, hidden)
        self.check_update = nn.Linear(hidden * 2, hidden)
        self.qubit_update = nn.Linear(hidden * 2, hidden)
        self.out = nn.Linear(hidden, 1)

        self.n_checks = checks
        self.n_qubits = qubits

    def forward(self, syndrome: torch.Tensor) -> torch.Tensor:
        batch = syndrome.shape[0]
        h = self.h.to(syndrome.device)

        c = self.check_embed(syndrome.unsqueeze(-1))
        q = self.qubit_embed(torch.zeros(batch, self.n_qubits, 1, device=syndrome.device))

        for _ in range(self.rounds):
            msg_c_to_q = torch.matmul(h.t(), c) / torch.clamp(h.sum(dim=0).view(1, -1, 1), min=1.0)
            q = torch.relu(self.qubit_update(torch.cat([q, msg_c_to_q], dim=-1)))

            msg_q_to_c = torch.matmul(h, q) / torch.clamp(h.sum(dim=1).view(1, -1, 1), min=1.0)
            c = torch.relu(self.check_update(torch.cat([c, msg_q_to_c], dim=-1)))

        logits = self.out(q).squeeze(-1)
        return logits


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 1234
    auto_balance: bool = True
    pos_weight_cap: float = 50.0


@dataclass
class TrainResult:
    train_loss: float
    val_loss: float
    val_bit_accuracy: float
    train_seconds: float


def _split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    val_fraction: float = 0.2,
) -> Tuple[TensorDataset, TensorDataset]:
    n = x.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)

    split = int(n * (1 - val_fraction))
    train_idx, val_idx = idx[:split], idx[split:]

    x_train = torch.tensor(x[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.float32)
    x_val = torch.tensor(x[val_idx], dtype=torch.float32)
    y_val = torch.tensor(y[val_idx], dtype=torch.float32)

    return TensorDataset(x_train, y_train), TensorDataset(x_val, y_val)


def _evaluate_loss_and_accuracy(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    model.eval()
    crit = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total = 0
    correct_bits = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = crit(logits, yb)

            preds = (torch.sigmoid(logits) > 0.5).float()
            correct_bits += int((preds == yb).sum().item())
            total += yb.numel()
            total_loss += float(loss.item()) * xb.shape[0]

    avg_loss = total_loss / max(len(loader.dataset), 1)
    bit_acc = correct_bits / max(total, 1)
    return avg_loss, bit_acc


def train_decoder(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    config: TrainConfig,
    device: str = "cpu",
) -> TrainResult:
    set_torch_seed(config.seed)
    np.random.seed(config.seed)

    train_ds, val_ds = _split_dataset(x, y)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    pos_weight_tensor = None
    if config.auto_balance:
        pos_fraction = float(np.mean(y))
        if pos_fraction > 0:
            pos_weight = min((1.0 - pos_fraction) / pos_fraction, config.pos_weight_cap)
            pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    t0 = time.perf_counter()
    for _ in range(config.epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

    train_seconds = time.perf_counter() - t0

    train_loss, _ = _evaluate_loss_and_accuracy(model, train_loader, device)
    val_loss, val_acc = _evaluate_loss_and_accuracy(model, val_loader, device)

    return TrainResult(
        train_loss=train_loss,
        val_loss=val_loss,
        val_bit_accuracy=val_acc,
        train_seconds=train_seconds,
    )


def benchmark_ai_decoder(
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    h_matrix: np.ndarray | None = None,
    threshold: float = 0.5,
    device: str = "cpu",
) -> Dict[str, float]:
    model.eval()
    xt = torch.tensor(x_test, dtype=torch.float32).to(device)
    yt = torch.tensor(y_test, dtype=torch.float32).cpu().numpy().astype(np.uint8)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(xt)
        preds = (torch.sigmoid(logits).cpu().numpy() > threshold).astype(np.uint8)
    elapsed = time.perf_counter() - t0

    bit_acc = float((preds == yt).mean())
    exact_acc = float(np.mean(np.all(preds == yt, axis=1)))

    metrics: Dict[str, float] = {
        "bit_accuracy": bit_acc,
        "exact_accuracy": exact_acc,
        "avg_decode_time_us": (elapsed / max(x_test.shape[0], 1)) * 1e6,
    }

    if h_matrix is not None:
        h = np.asarray(h_matrix, dtype=np.uint8)
        n_cols = min(h.shape[1], preds.shape[1], yt.shape[1])
        residual = (preds[:, :n_cols] ^ yt[:, :n_cols]).astype(np.uint8)
        residual_syn = (residual @ h[:, :n_cols].T) % 2
        metrics["syndrome_consistency"] = float(np.mean(np.all(residual_syn == 0, axis=1)))

    return metrics


def train_dense_and_gnn(
    code: QLDPCCode,
    p: float,
    train_shots: int = 50_000,
    test_shots: int = 10_000,
    device: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    x_train, y_train = code.generate_dataset(p=p, shots=train_shots, seed=1234)
    x_test, y_test = code.generate_dataset(p=p, shots=test_shots, seed=9999)

    dense = DenseDecoder(syndrome_dim=code.mx, n_qubits=code.n)
    dense_result = train_decoder(dense, x_train, y_train, TrainConfig(epochs=35), device=device)
    dense_bench = benchmark_ai_decoder(dense.to(device), x_test, y_test, device=device)

    gnn = SimpleGraphDecoder(code.hx)
    gnn_result = train_decoder(gnn, x_train, y_train, TrainConfig(epochs=35), device=device)
    gnn_bench = benchmark_ai_decoder(gnn.to(device), x_test, y_test, device=device)

    return {
        "dense": {
            "train_loss": dense_result.train_loss,
            "val_loss": dense_result.val_loss,
            "val_bit_accuracy": dense_result.val_bit_accuracy,
            "train_seconds": dense_result.train_seconds,
            **dense_bench,
        },
        "gnn": {
            "train_loss": gnn_result.train_loss,
            "val_loss": gnn_result.val_loss,
            "val_bit_accuracy": gnn_result.val_bit_accuracy,
            "train_seconds": gnn_result.train_seconds,
            **gnn_bench,
        },
    }
