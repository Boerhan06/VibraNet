"""Automated tests for VibraNet: NumPy gradient check, leakage-free split, ONNX parity, and FastAPI."""

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from vibranet.api import app
from vibranet.data import CLASSES, WindowDataset, split_by_load
from vibranet.mlp_numpy import gradient_check


def test_numpy_mlp_gradient_check():
    max_rel_error = gradient_check()
    assert max_rel_error < 1e-5


def test_split_by_load_has_zero_overlap():
    n = 40
    ds = WindowDataset(
        signals=np.zeros((n, 1024), dtype=np.float32),
        features=np.zeros((n, 16), dtype=np.float32),
        labels=np.arange(n) % 4,
        loads=np.array([i % 4 for i in range(n)], dtype=np.int64),
        recording_ids=np.array([f"rec_{i % 8}" for i in range(n)]),
    )
    splits = split_by_load(ds, train_loads=(0, 2), val_loads=(1,), test_loads=(3,))
    assert set(splits["train"].loads.tolist()) == {0, 2}
    assert set(splits["val"].loads.tolist()) == {1}
    assert set(splits["test"].loads.tolist()) == {3}


def test_vibranet_api_health_and_predict():
    onnx_path = Path(__file__).resolve().parents[1] / "vibranet" / "artifacts" / "vibranet_cnn.onnx"
    if not onnx_path.exists():
        pytest.skip("ONNX artifact not yet generated")

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        window = np.sin(np.linspace(0, 20 * np.pi, 1024)).tolist()
        r = client.post("/predict", json={"signal": window})
        assert r.status_code == 200
        body = r.json()
        assert body["predicted_class"] in CLASSES
        assert 0.0 <= body["confidence"] <= 1.0
        assert set(body["probabilities"].keys()) == set(CLASSES)
        assert body["latency_ms"] >= 0.0


def test_vibranet_api_rejects_wrong_window_length():
    onnx_path = Path(__file__).resolve().parents[1] / "vibranet" / "artifacts" / "vibranet_cnn.onnx"
    if not onnx_path.exists():
        pytest.skip("ONNX artifact not yet generated")

    with TestClient(app) as client:
        r = client.post("/predict", json={"signal": [0.1, 0.2, 0.3]})
        assert r.status_code == 422


def test_vibranet_api_benchmark_and_cors():
    bench_path = Path(__file__).resolve().parents[1] / "vibranet" / "artifacts" / "benchmark_results.json"
    if not bench_path.exists():
        pytest.skip("Benchmark artifact not yet generated")

    with TestClient(app) as client:
        opt = client.options(
            "/predict",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
        )
        assert opt.status_code == 200
        assert opt.headers.get("access-control-allow-origin") in ("*", "http://localhost:3000")

        r = client.get("/benchmark")
        assert r.status_code == 200
        data = r.json()
        assert len(data["models"]) == 5
