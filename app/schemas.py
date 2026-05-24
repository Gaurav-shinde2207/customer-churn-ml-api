from pydantic import BaseModel, Field


class ChurnPredictionRequest(BaseModel):
    features: list[float] = Field(
        ..., description="Ordered feature vector that matches the training data schema."
    )


class ChurnPredictionResponse(BaseModel):
    churn_prediction: bool = Field(..., description="Predicted churn label for the customer.")
    churn_probability: float | None = Field(
        None, description="Predicted probability of churn when available from the model."
    )
