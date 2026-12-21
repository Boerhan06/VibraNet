"""Stage 5: Standalone FastAPI service for VibraNet 1D-CNN ONNX inference."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
import json
from pathlib import Path
import time
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field

from vibranet.data import CLASSES

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


@lru_cache(maxsize=1)
def load_onnx_runtime() -> tuple[ort.InferenceSession, float, float]:
    onnx_path = ARTIFACT_DIR / "vibranet_cnn.onnx"
    norm_path = ARTIFACT_DIR / "onnx_norm.npz"
    if not onnx_path.exists() or not norm_path.exists():
        raise FileNotFoundError("VibraNet ONNX artifacts missing. Run `python -m vibranet.run_all` first.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    norm = np.load(norm_path)
    return sess, float(norm["mean"][0]), float(norm["std"][0])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_onnx_runtime()
    yield


app = FastAPI(
    title="VibraNet Signal API",
    description="Raw 1D bearing vibration classification served via ONNX Runtime.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SignalWindowRequest(BaseModel):
    signal: Annotated[list[float], Field(min_length=1024, max_length=1024)]


class SignalPredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    backend: str = "onnxruntime"


@app.get("/health")
def health() -> dict[str, str]:
    load_onnx_runtime()
    return {"status": "ok", "backend": "onnxruntime"}


@app.get("/benchmark")
def benchmark() -> dict[str, Any]:
    path = ARTIFACT_DIR / "benchmark_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/predict", response_model=SignalPredictionResponse)
def predict(req: SignalWindowRequest) -> SignalPredictionResponse:
    sess, mean, std = load_onnx_runtime()
    t0 = time.perf_counter()
    x = np.asarray(req.signal, dtype=np.float32)
    x_norm = ((x - mean) / std)[None, None, :]
    logits = sess.run(["logits"], {"signal": x_norm})[0][0]
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    pred_idx = int(np.argmax(probs))
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return SignalPredictionResponse(
        predicted_class=CLASSES[pred_idx],
        confidence=round(float(probs[pred_idx]), 4),
        probabilities={CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))},
        latency_ms=lat_ms,
    )
