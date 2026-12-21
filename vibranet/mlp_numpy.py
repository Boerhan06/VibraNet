"""Stage 2: Multi-Layer Perceptron from scratch in NumPy with gradient checking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from vibranet.baselines import ModelEvalResult, evaluate_predictions, measure_cpu_latency_ms
from vibranet.data import WindowDataset


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def cross_entropy_loss(probs: np.ndarray, y_true: np.ndarray) -> float:
    n = len(y_true)
    clipped = np.clip(probs[np.arange(n), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


class NumpyMLP:
    """Two-hidden-layer MLP in pure NumPy supporting SGD (momentum) and Adam."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        num_classes: int = 4,
        l2_reg: float = 1e-4,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        dims = [in_features, *hidden_dims, num_classes]
        self.params: dict[str, np.ndarray] = {}
        for i in range(len(dims) - 1):
            # He initialization for ReLU layers, Xavier-scale for output layer
            scale = np.sqrt(2.0 / dims[i]) if i < len(dims) - 2 else np.sqrt(1.0 / dims[i])
            self.params[f"W{i}"] = (rng.standard_normal((dims[i], dims[i + 1])) * scale).astype(
                np.float64
            )
            self.params[f"b{i}"] = np.zeros((1, dims[i + 1]), dtype=np.float64)
        self.num_layers = len(dims) - 1
        self.l2_reg = l2_reg
        self._cache: dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        h = X.astype(np.float64)
        self._cache = {"A0": h}
        for i in range(self.num_layers - 1):
            z = h @ self.params[f"W{i}"] + self.params[f"b{i}"]
            h = np.maximum(0.0, z)
            self._cache[f"Z{i}"] = z
            self._cache[f"A{i + 1}"] = h
        logits = h @ self.params[f"W{self.num_layers - 1}"] + self.params[f"b{self.num_layers - 1}"]
        probs = softmax(logits)
        self._cache["probs"] = probs
        return probs

    def loss(self, X: np.ndarray, y_true: np.ndarray) -> float:
        probs = self.forward(X)
        ce = cross_entropy_loss(probs, y_true)
        l2 = 0.5 * self.l2_reg * sum(
            float(np.sum(self.params[f"W{i}"] ** 2)) for i in range(self.num_layers)
        )
        return ce + l2

    def backward(self, y_true: np.ndarray) -> dict[str, np.ndarray]:
        n = len(y_true)
        grads: dict[str, np.ndarray] = {}
        d_logits = self._cache["probs"].copy()
        d_logits[np.arange(n), y_true] -= 1.0
        d_logits /= n

        d_h = d_logits
        for i in reversed(range(self.num_layers)):
            a_prev = self._cache[f"A{i}"]
            w = self.params[f"W{i}"]
            grads[f"W{i}"] = a_prev.T @ d_h + self.l2_reg * w
            grads[f"b{i}"] = np.sum(d_h, axis=0, keepdims=True)
            if i > 0:
                d_a = d_h @ w.T
                d_h = d_a * (self._cache[f"Z{i - 1}"] > 0)
        return grads

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        optimizer: str = "adam",
        lr: float = 1e-3,
        epochs: int = 120,
        batch_size: int = 64,
        seed: int = 42,
    ) -> list[float]:
        rng = np.random.default_rng(seed)
        n = len(X)
        losses: list[float] = []

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X[idx], y[idx]
                self.forward(xb)
                grads = self.backward(yb)
                step += 1

                if optimizer == "sgd":
                    for k in self.params:
                        m[k] = 0.9 * m[k] - lr * grads[k]
                        self.params[k] += m[k]
                elif optimizer == "adam":
                    for k in self.params:
                        m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                        v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] ** 2)
                        m_hat = m[k] / (1.0 - beta1 ** step)
                        v_hat = v[k] / (1.0 - beta2 ** step)
                        self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
                else:
                    raise ValueError(f"Unsupported optimizer: {optimizer}")

            losses.append(self.loss(X, y))
        return losses

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)


def gradient_check(
    in_features: int = 6,
    num_classes: int = 4,
    eps: float = 1e-6,
    seed: int = 7,
) -> float:
    """Compare analytical backprop gradients against central finite differences."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((8, in_features))
    y = rng.integers(0, num_classes, size=8)

    mlp = NumpyMLP(in_features=in_features, hidden_dims=(10, 6), num_classes=num_classes, l2_reg=1e-3, seed=seed)
    mlp.forward(X)
    analytical = mlp.backward(y)

    max_rel_error = 0.0
    for name, param in mlp.params.items():
        grad_a = analytical[name]
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + eps
            loss_plus = mlp.loss(X, y)

            param[idx] = orig - eps
            loss_minus = mlp.loss(X, y)

            param[idx] = orig
            grad_n = (loss_plus - loss_minus) / (2.0 * eps)
            denom = max(1e-8, abs(grad_a[idx]) + abs(grad_n))
            rel_err = abs(grad_a[idx] - grad_n) / denom
            if rel_err > max_rel_error:
                max_rel_error = float(rel_err)
            it.iternext()

    return max_rel_error


def run_numpy_mlp_benchmark(
    splits: dict[str, WindowDataset],
    artifact_dir: Path,
) -> tuple[ModelEvalResult, dict[str, Any]]:
    """Run gradient check, train NumPy MLP (SGD & Adam), and sanity-check vs sklearn."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    max_rel_err = gradient_check()
    if max_rel_err >= 1e-5:
        raise AssertionError(f"Gradient check failed: max_rel_error={max_rel_err:.2e}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(np.vstack([splits["train"].features, splits["val"].features]))
    y_train = np.concatenate([splits["train"].labels, splits["val"].labels])
    X_test = scaler.transform(splits["test"].features)
    y_test = splits["test"].labels

    mlp_sgd = NumpyMLP(in_features=X_train.shape[1], hidden_dims=(64, 32), num_classes=4, seed=42)
    mlp_sgd.fit(X_train, y_train, optimizer="sgd", lr=0.05, epochs=80, batch_size=64)
    sgd_f1 = float(f1_score(y_test, mlp_sgd.predict(X_test), average="macro"))

    mlp_adam = NumpyMLP(in_features=X_train.shape[1], hidden_dims=(64, 32), num_classes=4, seed=42)
    mlp_adam.fit(X_train, y_train, optimizer="adam", lr=1e-3, epochs=100, batch_size=64)

    weights_path = artifact_dir / "mlp_numpy.npz"
    np.savez_compressed(weights_path, **mlp_adam.params, mean=scaler.mean_, scale=scaler.scale_)
    size_kb = weights_path.stat().st_size / 1024.0
    lat_ms = measure_cpu_latency_ms(mlp_adam.predict, X_test)
    res = evaluate_predictions("MLP (NumPy)", y_test, mlp_adam.predict(X_test), lat_ms, size_kb)

    sk_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    sk_mlp.fit(X_train, y_train)
    sk_pred = sk_mlp.predict(X_test)

    details = {
        "gradient_check_max_rel_error": max_rel_err,
        "sgd_macro_f1": sgd_f1,
        "adam_macro_f1": res.macro_f1,
        "sklearn_mlp_accuracy": float(accuracy_score(y_test, sk_pred)),
        "sklearn_mlp_macro_f1": float(f1_score(y_test, sk_pred, average="macro")),
    }
    return res, details
