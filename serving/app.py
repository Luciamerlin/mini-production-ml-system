import json
import joblib
import pandas as pd
from fastapi import FastAPI
from serving.schemas import CustomerFeatures, PredictionResponse

app = FastAPI(
    title="Telecom Customer Churn Prediction API",
    version="1.0.0",
    description="Production REST inference service with Pydantic validation and graceful fallback.",
)

try:
    PREPROCESSOR = joblib.load("artifacts/preprocessor.joblib")
    MODEL = joblib.load("artifacts/churn_lgbm_model.joblib")
    with open("artifacts/model_metadata.json") as f:
        META = json.load(f)
    MODEL_LOADED = True
except Exception:
    PREPROCESSOR = None
    MODEL = None
    META = {"optimal_threshold": 0.5, "default_prior_churn_rate": 0.18}
    MODEL_LOADED = False

@app.get("/health")
def health_check():
    return {
        "status": "healthy" if MODEL_LOADED else "degraded",
        "model_loaded": MODEL_LOADED,
        "model_version": "lgbm-churn-v1.0",
        "decision_threshold": META["optimal_threshold"],
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(payload: CustomerFeatures):
    threshold = META["optimal_threshold"]
    try:
        if not MODEL_LOADED:
            raise RuntimeError("Model artifacts unavailable")
        row_df = pd.DataFrame([payload.model_dump(exclude={"customer_id"})])
        X_proc = PREPROCESSOR.transform(row_df)
        prob = float(MODEL.predict_proba(X_proc)[0, 1])
        fallback = False
    except Exception:
        prob = float(META["default_prior_churn_rate"])
        fallback = True

    pred = int(prob >= threshold)
    risk = "HIGH" if prob >= 0.65 else ("MEDIUM" if prob >= threshold else "LOW")
    return PredictionResponse(
        customer_id=payload.customer_id,
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        risk_tier=risk,
        model_version="lgbm-churn-v1.0",
        fallback_used=fallback,
    )
