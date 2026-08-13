import json
import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv

from src.api.schemas import CustomerFeatures

load_dotenv()

MODEL_DIR = Path(os.getenv("MODELS_DIR", "models")) / "latest"

_pipeline = joblib.load(MODEL_DIR / "model.pkl")
with open(MODEL_DIR / "metadata.json") as f:
    _metadata = json.load(f)

MODEL_VERSION = _metadata["version"]
MODEL_METADATA = _metadata

def predict_churn(features: CustomerFeatures) -> dict:
    df = pd.DataFrame([features.model_dump()])
    prediction = _pipeline.predict(df)[0]
    probability = _pipeline.predict_proba(df)[0][1]

    return{
        "churn_prediction":"Yes" if prediction == 1 else "No",
        "churn_probability": round(float(probability), 4),
        "model_version": MODEL_VERSION,
    }