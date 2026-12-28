import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
THRESHOLD = 0.5

model = XGBClassifier()
model.load_model(str(BASE_DIR / "models" / "xgb_fraud_model.json"))

with open(BASE_DIR / "models" / "feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)

with open(BASE_DIR / "app" / "sample_transactions.json") as f:
    SAMPLES = json.load(f)

app = FastAPI(
    title="Fraud Detection API",
    description="Scores a card transaction with an XGBoost fraud model.",
    version="1.0",
)


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "number_of_features": len(FEATURE_COLUMNS)}


@app.get("/samples")
def samples():
    return SAMPLES


@app.post("/predict")
def predict(transaction: Transaction):
    missing = [c for c in FEATURE_COLUMNS if c not in transaction.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    row = pd.DataFrame([transaction.features])[FEATURE_COLUMNS]
    probability = float(model.predict_proba(row)[0, 1])

    return {
        "fraud_probability": round(probability, 4),
        "is_fraud": probability >= THRESHOLD,
        "threshold": THRESHOLD,
    }