"""Minimal FastAPI inference service for real-time Mobile Money Fraud scoring.

Usage:
    uvicorn src.api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.preprocessing import RobustScaler
from tensorflow import keras

from src.model import compute_reconstruction_errors
from src.preprocess import transform_single_transaction

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"
ALLOWED_REPORT_FILES = frozenset(
    {
        "precision_recall_curve.png",
        "reconstruction_error_distribution.png",
    }
)


@dataclass
class ModelBundle:
    """In-memory inference artifacts loaded once at startup."""

    model: keras.Model
    scaler: RobustScaler
    threshold: float
    artifacts_dir: Path


class TransactionRequest(BaseModel):
    """Raw PaySim-compatible transaction payload for TRANSFER / CASH_OUT scoring."""

    step: int = Field(..., ge=0, description="Simulation hour index (1 unit = 1 hour).")
    type: Literal["TRANSFER", "CASH_OUT"] = Field(
        ..., description="Transaction type (domain-filtered to TRANSFER or CASH_OUT)."
    )
    amount: float = Field(..., ge=0.0, description="Transaction amount.")
    oldbalanceOrg: float = Field(..., ge=0.0, description="Origin balance before transaction.")
    newbalanceOrig: float = Field(..., ge=0.0, description="Origin balance after transaction.")
    oldbalanceDest: float = Field(..., ge=0.0, description="Destination balance before transaction.")
    newbalanceDest: float = Field(..., ge=0.0, description="Destination balance after transaction.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "step": 42,
                "type": "TRANSFER",
                "amount": 181000.0,
                "oldbalanceOrg": 181000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Fraud anomaly scoring output."""

    anomaly_score: float = Field(..., description="Per-transaction MSE reconstruction error.")
    threshold: float = Field(..., description="Validation-calibrated decision threshold.")
    is_fraud: bool = Field(..., description="True when anomaly_score >= threshold.")


def load_artifacts(artifacts_dir: Path | None = None) -> ModelBundle:
    """Load saved Keras model, RobustScaler, and calibrated threshold JSON."""
    base_dir = artifacts_dir or Path(os.getenv("ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))
    model_path = base_dir / "autoencoder.keras"
    scaler_path = base_dir / "scaler.joblib"
    threshold_path = base_dir / "threshold.json"

    missing = [p for p in (model_path, scaler_path, threshold_path) if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing inference artifacts: {missing_str}. "
            "Run `python -m src.train` followed by `python -m src.evaluate` first."
        )

    model = keras.models.load_model(model_path)
    scaler: RobustScaler = joblib.load(scaler_path)
    threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_data["threshold"])
    return ModelBundle(
        model=model,
        scaler=scaler,
        threshold=threshold,
        artifacts_dir=base_dir,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load ML artifacts once on startup so requests incur zero disk I/O."""
    app.state.bundle = load_artifacts()
    yield


app = FastAPI(
    title="Mobile Money Fraud Detection API",
    description="Autoencoder reconstruction-error scoring for PaySim TRANSFER & CASH_OUT transactions.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the lightweight risk-operations UI."""
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="UI asset not found.")
    return FileResponse(STATIC_INDEX_PATH)


@app.get("/metrics", include_in_schema=False)
def metrics() -> dict[str, Any]:
    """Return saved evaluation metrics and training split metadata for the UI."""
    bundle: ModelBundle | None = getattr(app.state, "bundle", None)
    base_dir = bundle.artifacts_dir if bundle is not None else DEFAULT_ARTIFACTS_DIR

    threshold_path = base_dir / "threshold.json"
    meta_path = base_dir / "train_metadata.json"

    return {
        "threshold_report": (
            json.loads(threshold_path.read_text(encoding="utf-8"))
            if threshold_path.exists()
            else None
        ),
        "train_metadata": (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists()
            else None
        ),
    }


@app.get("/reports/{filename}", include_in_schema=False)
def report_image(filename: str) -> FileResponse:
    """Serve allow-listed evaluation report plots."""
    if filename not in ALLOWED_REPORT_FILES:
        raise HTTPException(status_code=404, detail="Report file not found.")
    file_path = DEFAULT_REPORTS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Report has not been generated yet.")
    return FileResponse(file_path, media_type="image/png")


@app.get("/health")
def health() -> dict[str, str | float]:
    """Liveness check confirming model artifacts are loaded."""
    bundle: ModelBundle | None = getattr(app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return {"status": "ok", "threshold": bundle.threshold}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest) -> PredictionResponse:
    """Score a single mobile money transaction for fraud via MSE reconstruction error."""
    bundle: ModelBundle | None = getattr(app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    features = transform_single_transaction(tx.model_dump(), bundle.scaler)
    anomaly_score = float(compute_reconstruction_errors(bundle.model, features)[0])
    return PredictionResponse(
        anomaly_score=anomaly_score,
        threshold=bundle.threshold,
        is_fraud=anomaly_score >= bundle.threshold,
    )
