"""Stage 3: 1D-CNN in PyTorch on raw 1024-sample vibration windows with ablations."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(2)

from vibranet.baselines import ModelEvalResult, evaluate_predictions, measure_cpu_latency_ms
from vibranet.data import CLASSES, WindowDataset


class VibraCNN1D(nn.Module):
    """Configurable 1D-CNN for raw bearing vibration windows."""

    def __init__(
        self,
        num_classes: int = 4,
        num_blocks: int = 4,
        kernel_size: int = 7,
        use_bn: bool = True,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        padding = kernel_size // 2
        for b in range(num_blocks):
            out_ch = base_channels * (2 ** min(b, 2))
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool1d(kernel_size=2))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply Gaussian noise, random circular shift, and amplitude scaling on training batch."""
    b, _, length = x.shape
    scale = 0.8 + 0.4 * torch.rand((b, 1, 1), device=x.device, dtype=x.dtype)
    x_aug = x * scale + 0.05 * torch.randn_like(x)
    shift = int(torch.randint(0, length, (1,), device=x.device).item())
    return torch.roll(x_aug, shifts=shift, dims=-1)


@dataclass
class TrainConfig:
    num_blocks: int = 4
    kernel_size: int = 7
    use_bn: bool = True
    base_channels: int = 16
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 5
    seed: int = 42


def _normalize_signals(
    train_sig: np.ndarray, val_sig: np.ndarray, test_sig: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    mean = float(np.mean(train_sig))
    std = float(np.std(train_sig) + 1e-6)
    return (
        ((train_sig - mean) / std).astype(np.float32),
        ((val_sig - mean) / std).astype(np.float32),
        ((test_sig - mean) / std).astype(np.float32),
        mean,
        std,
    )


def _predict_batched(model: VibraCNN1D, x_np: np.ndarray, batch_size: int = 64) -> np.ndarray:
    preds: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size])
            preds.append(torch.argmax(model(xb), dim=1).numpy())
    return np.concatenate(preds)


def train_single_cnn(
    splits: dict[str, WindowDataset],
    cfg: TrainConfig,
) -> tuple[VibraCNN1D, float, float, float, dict[str, Any]]:
    """Train one 1D-CNN configuration with early stopping and LR scheduling."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    tr_s, val_s, te_s, mean, std = _normalize_signals(
        splits["train"].signals, splits["val"].signals, splits["test"].signals
    )

    tr_ds = TensorDataset(torch.from_numpy(tr_s[:, None, :]), torch.from_numpy(splits["train"].labels))
    val_x_np = val_s[:, None, :]
    val_y = splits["val"].labels
    te_x_np = te_s[:, None, :]

    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True)

    counts = np.bincount(splits["train"].labels, minlength=len(CLASSES)).astype(np.float32)
    weights = len(splits["train"].labels) / (len(CLASSES) * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    model = VibraCNN1D(
        num_classes=len(CLASSES),
        num_blocks=cfg.num_blocks,
        kernel_size=cfg.kernel_size,
        use_bn=cfg.use_bn,
        base_channels=cfg.base_channels,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    from sklearn.metrics import accuracy_score, f1_score

    for _epoch in range(cfg.epochs):
        model.train()
        for xb, yb in tr_loader:
            xb_aug = augment_batch(xb)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_aug)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_preds = _predict_batched(model, val_x_np, batch_size=cfg.batch_size)
        val_f1 = float(f1_score(val_y, val_preds, average="macro", zero_division=0))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_preds = _predict_batched(model, te_x_np, batch_size=cfg.batch_size)

    info = {
        "num_blocks": cfg.num_blocks,
        "kernel_size": cfg.kernel_size,
        "use_bn": cfg.use_bn,
        "best_val_macro_f1": best_val_f1,
        "test_accuracy": float(accuracy_score(splits["test"].labels, test_preds)),
        "test_macro_f1": float(f1_score(splits["test"].labels, test_preds, average="macro", zero_division=0)),
        "params": sum(p.numel() for p in model.parameters()),
    }
    del optimizer, scheduler, tr_loader, tr_ds
    gc.collect()
    return model, mean, std, best_val_f1, info


def run_cnn_and_ablations(
    splits: dict[str, WindowDataset],
    artifact_dir: Path,
) -> tuple[ModelEvalResult, list[dict[str, Any]], dict[str, Any]]:
    """Train baseline 1D-CNN, run ablations, save best model, and benchmark CPU latency."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        ("4blk_k7_bn", TrainConfig(num_blocks=4, kernel_size=7, use_bn=True)),
        ("3blk_k7_bn", TrainConfig(num_blocks=3, kernel_size=7, use_bn=True)),
        ("4blk_k15_bn", TrainConfig(num_blocks=4, kernel_size=15, use_bn=True)),
        ("4blk_k7_nobn", TrainConfig(num_blocks=4, kernel_size=7, use_bn=False)),
    ]

    ablations: list[dict[str, Any]] = []
    best_model: VibraCNN1D | None = None
    best_mean = 0.0
    best_std = 1.0
    best_val_f1 = -1.0
    best_name = ""

    for label, cfg in configs:
        model, mean, std, val_f1, info = train_single_cnn(splits, cfg)
        info["name"] = label
        ablations.append(info)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model = model
            best_mean = mean
            best_std = std
            best_name = label

    assert best_model is not None
    pt_path = artifact_dir / "cnn_pytorch.pt"
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "mean": best_mean,
            "std": best_std,
            "config_name": best_name,
            "num_blocks": best_model.features.__len__() // (4 if any(isinstance(m, nn.BatchNorm1d) for m in best_model.features) else 3),
            "kernel_size": best_model.features[0].kernel_size[0],
            "use_bn": any(isinstance(m, nn.BatchNorm1d) for m in best_model.features),
        },
        pt_path,
    )

    te_norm = ((splits["test"].signals - best_mean) / best_std).astype(np.float32)[:, None, :]

    def pt_predict(x_np: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.argmax(best_model(torch.from_numpy(x_np)), dim=1).numpy()

    lat_ms = measure_cpu_latency_ms(pt_predict, te_norm)
    y_pred = _predict_batched(best_model, te_norm, batch_size=64)

    size_kb = pt_path.stat().st_size / 1024.0
    res = evaluate_predictions("1D-CNN (PyTorch)", splits["test"].labels, y_pred, lat_ms, size_kb)
    return res, ablations, {"model": best_model, "mean": best_mean, "std": best_std, "best_name": best_name}
