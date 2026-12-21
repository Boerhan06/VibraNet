"""CWRU bearing dataset loader, windowing, feature extraction, and raw.csv dedup check."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import kurtosis, skew

CWRU_BASE_URL = "https://engineering.case.edu/sites/default/files"
CLASSES = ("normal", "inner_race", "outer_race", "bola")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# CWRU 12 kHz Drive End recordings (0.007" and 0.021" fault diameters + normal baseline)
# License: Case Western Reserve University Bearing Data Center (public academic/research use).
CWRU_MANIFEST: list[tuple[str, str, int]] = [
    ("97.mat", "normal", 0),
    ("98.mat", "normal", 1),
    ("99.mat", "normal", 2),
    ("100.mat", "normal", 3),
    ("105.mat", "inner_race", 0),
    ("106.mat", "inner_race", 1),
    ("107.mat", "inner_race", 2),
    ("108.mat", "inner_race", 3),
    ("118.mat", "bola", 0),
    ("119.mat", "bola", 1),
    ("120.mat", "bola", 2),
    ("121.mat", "bola", 3),
    ("130.mat", "outer_race", 0),
    ("131.mat", "outer_race", 1),
    ("132.mat", "outer_race", 2),
    ("133.mat", "outer_race", 3),
    ("209.mat", "inner_race", 0),
    ("210.mat", "inner_race", 1),
    ("211.mat", "inner_race", 2),
    ("212.mat", "inner_race", 3),
    ("222.mat", "bola", 0),
    ("223.mat", "bola", 1),
    ("224.mat", "bola", 2),
    ("225.mat", "bola", 3),
    ("234.mat", "outer_race", 0),
    ("235.mat", "outer_race", 1),
    ("236.mat", "outer_race", 2),
    ("237.mat", "outer_race", 3),
]

FEATURE_NAMES = [
    "rms",
    "peak_to_peak",
    "abs_max",
    "std",
    "kurtosis",
    "skewness",
    "crest_factor",
    "impulse_factor",
    "shape_factor",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_bandwidth",
    "dominant_freq_hz",
    "band_energy_low",
    "band_energy_mid",
    "band_energy_high",
]


@dataclass
class WindowDataset:
    signals: np.ndarray  # shape: (N, window_size)
    features: np.ndarray  # shape: (N, len(FEATURE_NAMES))
    labels: np.ndarray  # shape: (N,)
    loads: np.ndarray  # shape: (N,)
    recording_ids: np.ndarray  # shape: (N,)


def download_cwru(data_dir: Path) -> list[Path]:
    """Download CWRU .mat files if not already cached locally."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for filename, _, _ in CWRU_MANIFEST:
        dest = data_dir / filename
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{CWRU_BASE_URL}/{filename}"
            req = urllib.request.Request(url, headers={"User-Agent": "VibraNet/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                dest.write_bytes(resp.read())
        paths.append(dest)
    return paths


def _extract_de_signal(mat_path: Path) -> np.ndarray:
    mat = loadmat(mat_path)
    de_keys = [k for k in mat.keys() if k.endswith("_DE_time")]
    if not de_keys:
        raise KeyError(f"No *_DE_time channel found in {mat_path.name}: {list(mat.keys())}")
    return np.asarray(mat[de_keys[0]], dtype=np.float32).ravel()


def extract_window_features(window: np.ndarray, fs: float = 12000.0) -> np.ndarray:
    """Extract time-domain and FFT spectral features from a 1D vibration window."""
    w = np.asarray(window, dtype=np.float64)
    rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
    abs_w = np.abs(w)
    abs_max = float(np.max(abs_w))
    abs_mean = float(np.mean(abs_w) + 1e-12)
    p2p = float(np.max(w) - np.min(w))
    std = float(np.std(w) + 1e-12)
    kurt = float(kurtosis(w, fisher=False))
    skw = float(skew(w))
    crest = abs_max / rms
    impulse = abs_max / abs_mean
    shape = rms / abs_mean
    zcr = float(np.mean(np.diff(np.signbit(w))))

    freqs = np.fft.rfftfreq(len(w), d=1.0 / fs)
    mag = np.abs(np.fft.rfft(w - np.mean(w)))
    power = mag ** 2
    total_power = float(np.sum(power) + 1e-12)

    centroid = float(np.sum(freqs * power) / total_power)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * power) / total_power))
    dom_freq = float(freqs[int(np.argmax(mag))])

    low = float(np.sum(power[(freqs >= 0) & (freqs < 1000)]) / total_power)
    mid = float(np.sum(power[(freqs >= 1000) & (freqs < 3000)]) / total_power)
    high = float(np.sum(power[freqs >= 3000]) / total_power)

    return np.array(
        [
            rms,
            p2p,
            abs_max,
            std,
            kurt,
            skw,
            crest,
            impulse,
            shape,
            zcr,
            centroid,
            bandwidth,
            dom_freq,
            low,
            mid,
            high,
        ],
        dtype=np.float32,
    )


def build_cwru_dataset(
    data_dir: Path,
    window_size: int = 1024,
    stride: int = 1024,
) -> WindowDataset:
    """Load CWRU recordings and slice into non-overlapping 1D windows with hand-crafted features."""
    download_cwru(data_dir)

    all_signals: list[np.ndarray] = []
    all_features: list[np.ndarray] = []
    all_labels: list[int] = []
    all_loads: list[int] = []
    all_recs: list[str] = []

    for filename, label_name, load_hp in CWRU_MANIFEST:
        sig = _extract_de_signal(data_dir / filename)
        label_idx = CLASS_TO_IDX[label_name]
        rec_id = filename.replace(".mat", "")
        n_windows = (len(sig) - window_size) // stride + 1
        for i in range(n_windows):
            start = i * stride
            win = sig[start : start + window_size]
            all_signals.append(win)
            all_features.append(extract_window_features(win))
            all_labels.append(label_idx)
            all_loads.append(load_hp)
            all_recs.append(rec_id)

    return WindowDataset(
        signals=np.stack(all_signals).astype(np.float32),
        features=np.stack(all_features).astype(np.float32),
        labels=np.array(all_labels, dtype=np.int64),
        loads=np.array(all_loads, dtype=np.int64),
        recording_ids=np.array(all_recs),
    )


def split_by_load(
    ds: WindowDataset,
    train_loads: tuple[int, ...] = (0, 2),
    val_loads: tuple[int, ...] = (1,),
    test_loads: tuple[int, ...] = (3,),
) -> dict[str, WindowDataset]:
    """Split dataset strictly by motor load to prevent recording/window leakage."""
    splits: dict[str, WindowDataset] = {}
    for name, target_loads in (("train", train_loads), ("val", val_loads), ("test", test_loads)):
        mask = np.isin(ds.loads, target_loads)
        splits[name] = WindowDataset(
            signals=ds.signals[mask],
            features=ds.features[mask],
            labels=ds.labels[mask],
            loads=ds.loads[mask],
            recording_ids=ds.recording_ids[mask],
        )
    return splits


def load_raw_csv_deduped(raw_csv_path: Path) -> tuple[pd.DataFrame, pd.Series, int]:
    """Load VibraCheck raw.csv and drop duplicate id_rekaman rows to eliminate split leakage."""
    from src.features import KOLOM_FITUR_MENTAH, bersihkan_target

    df = pd.read_csv(raw_csv_path)
    total_rows = len(df)
    df_dedup = df.drop_duplicates(subset=["id_rekaman"], keep="first").reset_index(drop=True)
    removed = total_rows - len(df_dedup)
    X = df_dedup[KOLOM_FITUR_MENTAH].copy()
    y = bersihkan_target(df_dedup["kondisi"])
    return X, y, removed
