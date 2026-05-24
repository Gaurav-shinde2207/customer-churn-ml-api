from pathlib import Path

import joblib
from sklearn.base import ClassifierMixin

from .logger import get_logger

MODEL_PATH = Path(__file__).resolve().parent / "model" / "churn_model.pkl"
logger = get_logger("predictor")


def load_model(model_path: Path = MODEL_PATH) -> ClassifierMixin:
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")

    logger.info("Loading model from %s", model_path)
    return joblib.load(model_path)


MODEL = load_model()


def predict_churn(features: list[float]) -> tuple[bool, float | None]:
    logger.info("Running churn prediction on feature vector of length %s", len(features))

    prediction = MODEL.predict([features])[0]
    probability = None

    if hasattr(MODEL, "predict_proba"):
        proba = MODEL.predict_proba([features])
        probability = float(proba[0][1])

    return bool(prediction), probability
