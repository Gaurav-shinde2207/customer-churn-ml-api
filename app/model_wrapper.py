from __future__ import annotations

from typing import Any

import numpy as np


class TunedThresholdClassifier:
    """Classifier wrapper that applies a business-tuned churn threshold."""

    def __init__(self, estimator: Any, threshold: float = 0.5, positive_class_index: int = 1):
        self.estimator = estimator
        self.threshold = threshold
        self.positive_class_index = positive_class_index

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        churn_probability = self.predict_proba(X)[:, self.positive_class_index]
        return (churn_probability >= self.threshold).astype(int)

    @property
    def classes_(self) -> Any:
        return getattr(self.estimator, "classes_", None)

    @property
    def feature_importances_(self) -> Any:
        return getattr(self.estimator, "feature_importances_", None)
