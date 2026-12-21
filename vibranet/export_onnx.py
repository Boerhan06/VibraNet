"""Stage 4: Export PyTorch 1D-CNN to ONNX and benchmark ONNX Runtime CPU inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from vibranet.baselines import ModelEvalResult, evaluate_predictions, measure_cpu_latency_ms
from vibranet.cnn_pytorch import VibraCNN1D
from vibranet.data import WindowDataset


def export_and_benchmark_onnx(
    model: VibraCNN1D,
    mean: float,
    std: float,
    splits: dict[str, WindowDataset],
    artifact_dir: Path,
) -> tuple[ModelEvalResult, dict[str, Any]]:
    """Export 1D-CNN to ONNX, verify logit parity, and benchmark ONNX Runtime latency."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifact_dir / "vibranet_cnn.onnx"
    model.eval()

    dummy = torch.randn(1, 1, splits["test"].signals.shape[1], dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["signal"],
        output_names=["logits"],
        dynamic_axes={"signal": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    te_norm = ((splits["test"].signals - mean) / std).astype(np.float32)[:, None, :]
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(te_norm[:32])).numpy()
    ort_logits_sample = sess.run(["logits"], {"signal": te_norm[:32]})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits_sample)))

    def ort_predict(x_np: np.ndarray) -> np.ndarray:
        logits = sess.run(["logits"], {"signal": x_np})[0]
        return np.argmax(logits, axis=1)

    lat_ms = measure_cpu_latency_ms(ort_predict, te_norm)
    y_pred = ort_predict(te_norm)
    size_kb = onnx_path.stat().st_size / 1024.0
    res = evaluate_predictions("1D-CNN (ONNX)", splits["test"].labels, y_pred, lat_ms, size_kb)

    np.savez(artifact_dir / "onnx_norm.npz", mean=np.array([mean], dtype=np.float32), std=np.array([std], dtype=np.float32))
    return res, {"max_logit_diff": max_diff, "onnx_path": str(onnx_path)}
