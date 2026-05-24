from fastapi import FastAPI, HTTPException

from .logger import get_logger
from .predictor import predict_churn
from .schemas import ChurnPredictionRequest, ChurnPredictionResponse

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description="Predict whether a customer will churn using a trained RandomForest model.",
)
logger = get_logger("customer_churn_api")


@app.post("/predict", response_model=ChurnPredictionResponse, summary="Predict customer churn")
def predict_endpoint(payload: ChurnPredictionRequest) -> ChurnPredictionResponse:
    try:
        churn_prediction, churn_probability = predict_churn(payload.features)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return ChurnPredictionResponse(
        churn_prediction=churn_prediction,
        churn_probability=churn_probability,
    )
