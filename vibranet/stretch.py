"""Stretch goals: Cross-load generalization, TinyML C++ header export, and 1D Grad-CAM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from vibranet.cnn_pytorch import TrainConfig, VibraCNN1D, train_single_cnn
from vibranet.data import CLASSES, WindowDataset, split_by_load


def run_cross_load_matrix(ds: WindowDataset) -> list[dict[str, Any]]:
    """Train on each single motor load (0..3 HP) and evaluate on all other loads."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score

    results: list[dict[str, Any]] = []
    for train_hp in (0, 1, 2, 3):
        other_hps = tuple(hp for hp in (0, 1, 2, 3) if hp != train_hp)
        splits = split_by_load(ds, train_loads=(train_hp,), val_loads=(train_hp,), test_loads=other_hps)

        rf = RandomForestClassifier(n_estimators=150, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(splits["train"].features, splits["train"].labels)
        rf_f1 = float(f1_score(splits["test"].labels, rf.predict(splits["test"].features), average="macro", zero_division=0))

        cfg = TrainConfig(num_blocks=4, kernel_size=7, use_bn=True, epochs=15, patience=4)
        cnn_m, _, _, _, cnn_info = train_single_cnn(splits, cfg)
        del cnn_m
        results.append(
            {
                "train_load_hp": train_hp,
                "test_loads_hp": list(other_hps),
                "rf_macro_f1": rf_f1,
                "cnn_macro_f1": cnn_info["test_macro_f1"],
            }
        )
    return results


def _fold_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm1d parameters into Conv1d weights/bias for minimal C++ inference."""
    w = conv.weight.detach().numpy()
    b = conv.bias.detach().numpy() if conv.bias is not None else np.zeros(w.shape[0], dtype=np.float32)
    gamma = bn.weight.detach().numpy()
    beta = bn.bias.detach().numpy()
    mean = bn.running_mean.detach().numpy()
    var = bn.running_var.detach().numpy()
    inv_std = gamma / np.sqrt(var + bn.eps)
    w_folded = w * inv_std[:, None, None]
    b_folded = (b - mean) * inv_std + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def _format_c_array(arr: np.ndarray, name: str) -> str:
    flat = ", ".join(f"{float(v):.6f}f" for v in arr.ravel())
    return f"static const float {name}[{arr.size}] = {{ {flat} }};"


def export_tinyml_cpp_header(
    model: VibraCNN1D,
    mean: float,
    std: float,
    out_path: Path,
) -> dict[str, Any]:
    """Export folded 1D-CNN weights and self-contained C++ inference function to a .h header."""
    model.eval()
    conv_layers: list[tuple[np.ndarray, np.ndarray, int, int, int]] = []
    modules = list(model.features)
    i = 0
    while i < len(modules):
        if isinstance(modules[i], nn.Conv1d):
            conv = modules[i]
            if i + 1 < len(modules) and isinstance(modules[i + 1], nn.BatchNorm1d):
                w, b = _fold_conv_bn(conv, modules[i + 1])
            else:
                w = conv.weight.detach().numpy().astype(np.float32)
                b = (
                    conv.bias.detach().numpy().astype(np.float32)
                    if conv.bias is not None
                    else np.zeros(w.shape[0], dtype=np.float32)
                )
            conv_layers.append((w, b, conv.in_channels, conv.out_channels, conv.kernel_size[0]))
        i += 1

    fc_w = model.classifier.weight.detach().numpy().astype(np.float32)
    fc_b = model.classifier.bias.detach().numpy().astype(np.float32)

    lines = [
        "#pragma once",
        "#include <cmath>",
        "#include <cstddef>",
        "",
        f"static constexpr float VIBRANET_NORM_MEAN = {mean:.6f}f;",
        f"static constexpr float VIBRANET_NORM_STD = {std:.6f}f;",
        f"static constexpr int VIBRANET_NUM_CLASSES = {len(CLASSES)};",
        "",
    ]
    for idx, (w, b, _, _, _) in enumerate(conv_layers):
        lines.append(_format_c_array(w, f"CONV{idx}_W"))
        lines.append(_format_c_array(b, f"CONV{idx}_B"))
    lines.append(_format_c_array(fc_w, "FC_W"))
    lines.append(_format_c_array(fc_b, "FC_B"))

    max_ch = max(c[3] for c in conv_layers)
    lines.extend(
        [
            "",
            "inline void vibranet_conv1d_relu_pool2(",
            "    const float* in_buf, int in_ch, int in_len,",
            "    const float* w, const float* b, int out_ch, int k_size,",
            "    float* out_buf, int& out_len) {",
            "  const int pad = k_size / 2;",
            "  out_len = in_len / 2;",
            "  for (int oc = 0; oc < out_ch; ++oc) {",
            "    for (int t = 0; t < out_len; ++t) {",
            "      float best = -1e30f;",
            "      for (int p = 0; p < 2; ++p) {",
            "        int pos = t * 2 + p;",
            "        float acc = b[oc];",
            "        for (int ic = 0; ic < in_ch; ++ic) {",
            "          for (int k = 0; k < k_size; ++k) {",
            "            int idx = pos + k - pad;",
            "            if (idx >= 0 && idx < in_len) {",
            "              acc += in_buf[ic * in_len + idx] * w[(oc * in_ch + ic) * k_size + k];",
            "            }",
            "          }",
            "        }",
            "        float act = acc > 0.0f ? acc : 0.0f;",
            "        if (act > best) best = act;",
            "      }",
            "      out_buf[oc * out_len + t] = best;",
            "    }",
            "  }",
            "}",
            "",
            "inline int vibranet_predict_1024(const float* raw_signal, float* out_logits) {",
            f"  static float buf_a[{max_ch * 1024}];",
            f"  static float buf_b[{max_ch * 512}];",
            "  for (int i = 0; i < 1024; ++i) {",
            "    buf_a[i] = (raw_signal[i] - VIBRANET_NORM_MEAN) / VIBRANET_NORM_STD;",
            "  }",
            "  int cur_len = 1024;",
            "  float* src = buf_a;",
            "  float* dst = buf_b;",
        ]
    )
    for idx, (_, _, in_ch, out_ch, k_size) in enumerate(conv_layers):
        lines.extend(
            [
                f"  vibranet_conv1d_relu_pool2(src, {in_ch}, cur_len, CONV{idx}_W, CONV{idx}_B, {out_ch}, {k_size}, dst, cur_len);",
                "  { float* tmp = src; src = dst; dst = tmp; }",
            ]
        )
    last_ch = conv_layers[-1][3]
    lines.extend(
        [
            f"  float pooled[{last_ch}];",
            f"  for (int c = 0; c < {last_ch}; ++c) {{",
            "    float s = 0.0f;",
            "    for (int t = 0; t < cur_len; ++t) s += src[c * cur_len + t];",
            "    pooled[c] = s / static_cast<float>(cur_len);",
            "  }",
            "  int best_cls = 0;",
            "  for (int c = 0; c < VIBRANET_NUM_CLASSES; ++c) {",
            "    float acc = FC_B[c];",
            f"    for (int f = 0; f < {last_ch}; ++f) acc += pooled[f] * FC_W[c * {last_ch} + f];",
            "    out_logits[c] = acc;",
            "    if (acc > out_logits[best_cls]) best_cls = c;",
            "  }",
            "  return best_cls;",
            "}",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"header_path": str(out_path), "header_size_kb": out_path.stat().st_size / 1024.0}


def generate_gradcam_plot(
    model: VibraCNN1D,
    mean: float,
    std: float,
    test_ds: WindowDataset,
    out_path: Path,
) -> str:
    """Compute 1D Grad-CAM saliency for one sample per class and save figure."""
    model.eval()
    target_conv: nn.Conv1d | None = None
    for m in model.features:
        if isinstance(m, nn.Conv1d):
            target_conv = m
    assert target_conv is not None

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    h_fwd = target_conv.register_forward_hook(lambda _m, _i, o: activations.append(o))
    h_bwd = target_conv.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))

    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(10, 8), sharex=True)
    for idx, cls_name in enumerate(CLASSES):
        pos = int(np.where(test_ds.labels == idx)[0][0])
        raw_win = test_ds.signals[pos]
        x = torch.tensor(((raw_win - mean) / std)[None, None, :], dtype=torch.float32)

        activations.clear()
        gradients.clear()
        model.zero_grad()
        logits = model(x)
        pred_idx = int(torch.argmax(logits, dim=1).item())
        logits[0, pred_idx].backward()

        act = activations[0].detach()[0]
        grad = gradients[0].detach()[0]
        weights = grad.mean(dim=-1, keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        cam_up = torch.nn.functional.interpolate(
            cam[None, None, :], size=len(raw_win), mode="linear", align_corners=False
        )[0, 0].numpy()
        cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)

        ax = axes[idx]
        t = np.arange(len(raw_win))
        ax.plot(t, raw_win, color="#1f2937", linewidth=0.7, label="Signal")
        ax.fill_between(
            t,
            raw_win.min(),
            raw_win.max(),
            where=cam_up > 0.5,
            color="#ef4444",
            alpha=0.25,
            label="High saliency (>0.5)",
        )
        ax.set_ylabel(cls_name)
        ax.set_title(f"True: {cls_name} | Pred: {CLASSES[pred_idx]}", fontsize=9)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Sample index (12 kHz)")
    fig.suptitle("VibraNet 1D-CNN Grad-CAM Saliency by Bearing Fault Class", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    h_fwd.remove()
    h_bwd.remove()
    return str(out_path)
