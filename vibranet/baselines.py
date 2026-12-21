"""Stage 1: Leakage-free Random Forest & XGBoost baselines (CWRU + raw.csv dedup)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from vibranet.data import CLASSES, WindowDataset, load_raw_csv_deduped


@dataclass
class ModelEvalResult:
    name: str
    accuracy: float
    macro_f1: float
    recall_per_class: dict[str, float]
    latency_ms: float
    model_size_kb: float
    confusion_matrix: list[list[int]]
    y_pred: np.ndarray


def measure_cpu_latency_ms(predict_fn, X_sample: np.ndarray, n_runs: int = 300) -> float:
    """Measure average single-window CPU inference latency in milliseconds."""
    single = X_sample[:1]
    for _ in range(10):
        predict_fn(single)
    t0 = time.perf_counter()
    for i in range(n_runs):
        row = X_sample[i % len(X_sample) : (i % len(X_sample)) + 1]
        predict_fn(row)
    return ((time.perf_counter() - t0) / n_runs) * 1000.0


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    latency_ms: float,
    model_size_kb: float,
) -> ModelEvalResult:
    acc = float(accuracy_score(y_true, y_pred))
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    recalls = recall_score(y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
    recall_map = {CLASSES[i]: float(recalls[i]) for i in range(len(CLASSES))}
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()
    return ModelEvalResult(
        name=name,
        accuracy=acc,
        macro_f1=mf1,
        recall_per_class=recall_map,
        latency_ms=latency_ms,
        model_size_kb=model_size_kb,
        confusion_matrix=cm,
        y_pred=y_pred,
    )


def run_cwru_baselines(
    splits: dict[str, WindowDataset],
    artifact_dir: Path,
) -> tuple[list[ModelEvalResult], dict[str, Any]]:
    """Train and evaluate Random Forest & XGBoost on CWRU hand-crafted features."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    X_train = np.vstack([splits["train"].features, splits["val"].features])
    y_train = np.concatenate([splits["train"].labels, splits["val"].labels])
    X_test = splits["test"].features
    y_test = splits["test"].labels

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_path = artifact_dir / "rf_cwru.joblib"
    joblib.dump(rf, rf_path, compress=3)
    rf_size_kb = rf_path.stat().st_size / 1024.0
    rf_lat = measure_cpu_latency_ms(rf.predict, X_test)
    rf_res = evaluate_predictions("Random Forest", y_test, rf.predict(X_test), rf_lat, rf_size_kb)

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1,
    )
    xgb.fit(X_train, y_train)
    xgb_path = artifact_dir / "xgb_cwru.joblib"
    joblib.dump(xgb, xgb_path, compress=3)
    xgb_size_kb = xgb_path.stat().st_size / 1024.0
    xgb_lat = measure_cpu_latency_ms(xgb.predict, X_test)
    xgb_res = evaluate_predictions("XGBoost", y_test, xgb.predict(X_test), xgb_lat, xgb_size_kb)

    return [rf_res, xgb_res], {"rf": rf, "xgb": xgb}


def run_raw_csv_dedup_benchmark(raw_csv_path: Path) -> dict[str, Any]:
    """Re-run VibraCheck raw.csv RF & XGBoost after removing duplicate id_rekaman rows."""
    from src.features import tambah_fitur

    X, y, removed_dups = load_raw_csv_deduped(raw_csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    rf_pipe = Pipeline(
        [
            ("fe", FunctionTransformer(tambah_fitur, validate=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=16,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_pred = rf_pipe.predict(X_test)

    classes_sorted = sorted(y.unique())
    label_to_idx = {c: i for i, c in enumerate(classes_sorted)}
    y_train_idx = y_train.map(label_to_idx).to_numpy()
    y_test_idx = y_test.map(label_to_idx).to_numpy()

    xgb_pipe = Pipeline(
        [
            ("fe", FunctionTransformer(tambah_fitur, validate=False)),
            ("scaler", StandardScaler()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.08,
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_pipe.fit(X_train, y_train_idx)
    xgb_pred = xgb_pipe.predict(X_test)

    return {
        "rows_after_dedup": len(X),
        "duplicate_id_rekaman_removed": removed_dups,
        "rf_accuracy": float(accuracy_score(y_test, rf_pred)),
        "rf_macro_f1": float(f1_score(y_test, rf_pred, average="macro")),
        "xgb_accuracy": float(accuracy_score(y_test_idx, xgb_pred)),
        "xgb_macro_f1": float(f1_score(y_test_idx, xgb_pred, average="macro")),
    }
