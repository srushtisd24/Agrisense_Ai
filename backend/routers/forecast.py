"""
Forecast Router — Local Model Crop & Disease Forecasting
GET /forecast  →  Returns time-series forecast for disease risk and yield index

Model loading priority:
  1. agrisense_lstm_model.h5      ← Keras/TF LSTM (preferred)
  2. forecast_model.pkl           ← scikit-learn / any pickle
  3. forecast_model.pt            ← PyTorch model
  4. Heuristic fallback           ← seasonal math, no external API

Place your model file in: backend/models/
"""

from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel
from typing import List
import logging, os, math

logger = logging.getLogger(__name__)
router = APIRouter()

# ─── Model directory ─────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ─── Schemas ─────────────────────────────────────────────────────────────────
class KPI(BaseModel):
    label: str
    value: str

class ForecastResult(BaseModel):
    crop: str
    region: str
    season: str
    forecast_days: int
    labels: List[str]
    risk: List[float]
    yield_index: List[float]
    kpis: List[KPI]
    model_version: str = "local-forecast-v1"


# ─── Model loader (cached) ────────────────────────────────────────────────────
_forecast_model = None
_model_type = None   # "keras" | "sklearn" | "torch" | "heuristic"

def load_forecast_model():
    """Try loading a local forecast model. Falls back to heuristic if none found."""
    global _forecast_model, _model_type

    if _model_type is not None:
        return _model_type

    # 1. Keras / TensorFlow LSTM
    keras_path = os.path.join(MODELS_DIR, "agrisense_lstm_model.h5")
    if os.path.exists(keras_path):
        try:
            import tensorflow as tf
            _forecast_model = tf.keras.models.load_model(keras_path)
            _model_type = "keras"
            logger.info(f"✅ Loaded Keras LSTM: {keras_path}")
            return _model_type
        except Exception as e:
            logger.warning(f"Keras load failed: {e}")

    # 2. Pickle (scikit-learn, XGBoost, etc.)
    pkl_path = os.path.join(MODELS_DIR, "forecast_model.pkl")
    if os.path.exists(pkl_path):
        try:
            import pickle
            with open(pkl_path, "rb") as f:
                _forecast_model = pickle.load(f)
            _model_type = "sklearn"
            logger.info(f"✅ Loaded pickle forecast model: {pkl_path}")
            return _model_type
        except Exception as e:
            logger.warning(f"Pickle load failed: {e}")

    # 3. PyTorch
    pt_path = os.path.join(MODELS_DIR, "forecast_model.pt")
    if os.path.exists(pt_path):
        try:
            import torch
            _forecast_model = torch.load(pt_path, map_location="cpu")
            _forecast_model.eval()
            _model_type = "torch"
            logger.info(f"✅ Loaded PyTorch forecast model: {pt_path}")
            return _model_type
        except Exception as e:
            logger.warning(f"PyTorch load failed: {e}")

    # 4. Heuristic fallback — no external API
    logger.info("No forecast model found — using seasonal heuristic fallback")
    _model_type = "heuristic"
    return _model_type


# ─── Inference helpers ────────────────────────────────────────────────────────

def _heuristic_forecast(crop: str, season: str, days: int) -> tuple:
    """
    Deterministic seasonal heuristic. Replace with real model inference
    once your weights are dropped into backend/models/.
    """
    season_risk  = {"kharif": 45, "rabi": 30, "zaid": 25, "summer": 35}.get(season.lower(), 35)
    crop_yield   = {
        "tomato": 70, "maize": 72, "rice": 66,
        "sugarcane": 74, "cotton": 63
    }.get(crop.lower(), 65)

    risk, yield_idx = [], []
    for i in range(days):
        t     = i / max(days - 1, 1)
        noise = math.sin(i * 1.7) * 5 + math.cos(i * 0.9) * 3
        r = round(max(0, min(100, season_risk + 15 * math.sin(math.pi * t) + noise)), 1)
        y = round(max(0, min(100, crop_yield  -  8 * t + 4 * math.sin(math.pi * t * 2) + noise * 0.5)), 1)
        risk.append(r)
        yield_idx.append(y)

    return risk, yield_idx


def _build_input_features(crop: str, region: str, season: str, days: int):
    """
    Build a feature vector to pass to your model.
    Adapt this to match whatever input shape your model expects.
    """
    crop_map   = {"cotton": 0, "maize": 1, "rice": 2, "sugarcane": 3, "tomato": 4}
    season_map = {"kharif": 0, "rabi": 1, "zaid": 2, "summer": 3}
    return [crop_map.get(crop.lower(), 7), season_map.get(season.lower(), 0), days]


def _run_model_inference(model_type: str, crop: str, region: str, season: str, days: int):
    """
    Dispatch to the right inference path.
    Returns (risk: List[float], yield_index: List[float]).
    """
    features = _build_input_features(crop, region, season, days)

    if model_type == "keras":
        import numpy as np
        # ── Reshape to match your LSTM's expected input shape ─────────────────
        # Adjust (1, 1, len(features)) to (batch, timesteps, feature_dim)
        x = np.array(features, dtype=float).reshape(1, 1, -1)
        predictions = _forecast_model.predict(x, verbose=0)
        flat = predictions.flatten()
        half = len(flat) // 2
        risk      = [round(float(max(0, min(100, v))), 1) for v in flat[:half]]
        yield_idx = [round(float(max(0, min(100, v))), 1) for v in flat[half: half * 2]]
        risk      = (risk      + risk[-1:]      * days)[:days]
        yield_idx = (yield_idx + yield_idx[-1:] * days)[:days]
        return risk, yield_idx

    elif model_type == "sklearn":
        import numpy as np
        x    = np.array(features, dtype=float).reshape(1, -1)
        pred = float(_forecast_model.predict(x)[0])
        # If single-step, repeat for all days; replace with multi-step logic as needed
        risk      = [round(max(0, min(100, pred)),       1)] * days
        yield_idx = [round(max(0, min(100, 100 - pred)), 1)] * days
        return risk, yield_idx

    elif model_type == "torch":
        import torch, numpy as np
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out  = _forecast_model(x).squeeze().numpy()
        flat = out.flatten()
        half = len(flat) // 2
        risk      = [round(float(max(0, min(100, v))), 1) for v in flat[:half]]
        yield_idx = [round(float(max(0, min(100, v))), 1) for v in flat[half: half * 2]]
        risk      = (risk      + risk[-1:]      * days)[:days]
        yield_idx = (yield_idx + yield_idx[-1:] * days)[:days]
        return risk, yield_idx

    else:  # heuristic
        return _heuristic_forecast(crop, season, days)


# ─── API endpoint ─────────────────────────────────────────────────────────────
@router.get(
    "/forecast",
    response_model=ForecastResult,
    summary="Forecast disease risk and crop yield (local model)",
)
async def get_forecast(
    crop:   str = Query(...,      description="Crop type (e.g. tomato, potato)"),
    region: str = Query("",       description="Geographic region"),
    season: str = Query("kharif", description="Farming season"),
    days:   int = Query(14, ge=7, le=90, description="Forecast window in days"),
):
    try:
        model_type                  = load_forecast_model()
        risk_series, yield_series   = _run_model_inference(model_type, crop, region, season, days)

        labels      = [f"Day {i+1}" for i in range(days)]
        avg_risk    = round(sum(risk_series) / len(risk_series), 1)
        peak_day    = risk_series.index(max(risk_series)) + 1
        final_yield = yield_series[-1]
        trend       = "↑" if yield_series[-1] > yield_series[0] else "↓"

        kpis = [
            KPI(label="Avg Disease Risk", value=f"{avg_risk}%"),
            KPI(label="Peak Risk Day",    value=f"Day {peak_day}"),
            KPI(label="Yield Forecast",   value=f"{final_yield} {trend}"),
        ]

        version_tag = {
            "keras":     "agrisense-lstm-v1",
            "sklearn":   "agrisense-sklearn-v1",
            "torch":     "agrisense-torch-v1",
            "heuristic": "agrisense-heuristic-v1",
        }.get(model_type, "local-forecast-v1")

        return ForecastResult(
            crop=crop.capitalize(), region=region or "General",
            season=season, forecast_days=days,
            labels=labels, risk=risk_series, yield_index=yield_series,
            kpis=kpis, model_version=version_tag,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Forecast error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")
