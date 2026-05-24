# Customer Churn Prediction ML API

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Production_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML_Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

Production-style machine learning API for predicting customer churn with a recall-focused model selection pipeline, threshold optimization, SMOTE imbalance handling, model comparison, and FastAPI-based inference.

<!-- Add project hero screenshot here: docs/images/swagger-demo.png -->

## Project Overview

Customer churn prediction helps businesses identify customers who are likely to leave before the revenue loss happens. In subscription, telecom, SaaS, and financial services environments, even a modest improvement in churn detection can unlock more effective retention campaigns, better customer success prioritization, and lower acquisition replacement cost.

This project is built as a practical machine learning engineering system, not just a notebook experiment. It includes a trained inference API, reproducible training pipeline, model comparison, imbalance handling, threshold tuning, evaluation artifacts, logging, Docker support, and Swagger documentation.

The model selection strategy is intentionally business-aware: churn use cases usually care more about recall than raw accuracy because a false negative means an at-risk customer is missed entirely.

## Key Features

- FastAPI inference endpoint for real-time churn prediction.
- Swagger UI for interactive API documentation and testing.
- Modular training pipeline with preprocessing, model training, evaluation, and artifact persistence.
- Multi-model comparison across RandomForest, XGBoost, GradientBoosting, and LogisticRegression.
- Hyperparameter optimization for tree-based models.
- SMOTE-based class imbalance handling.
- Probability calibration and threshold tuning.
- Recall and F1-focused final model selection.
- Detailed confusion matrix analysis for false positives and false negatives.
- Evaluation visualizations: confusion matrix heatmaps, ROC curve, precision-recall curve, and feature importance.
- Dockerized API runtime.
- Logging for training and inference workflows.

## Project Architecture

```text
customer-churn-ml-api/
├── app/
│   ├── main.py                    # FastAPI application and /predict route
│   ├── predictor.py               # Model loading and inference helper
│   ├── schemas.py                 # Pydantic request/response schemas
│   ├── logger.py                  # Shared logging configuration
│   ├── model_wrapper.py           # Tuned threshold classifier wrapper
│   └── model/
│       ├── churn_model.pkl         # Best trained model artifact
│       ├── preprocessing_pipeline.pkl
│       ├── evaluation_metrics.json
│       ├── model_comparison.csv
│       └── plots/
│           ├── confusion_matrix_*.png
│           ├── roc_curve_best_model.png
│           ├── precision_recall_curve_best_model.png
│           └── feature_importance_best_model.png
├── data/
│   └── churn.csv                  # Local dataset, ignored by git
├── logs/                          # Runtime logs, ignored by git
├── notebooks/                     # Optional exploration notebooks
├── tests/                         # Test suite placeholder
├── Dockerfile
├── requirements.txt
├── train_model.py                 # Production-style ML training pipeline
├── .gitignore
└── README.md
```

## ML Pipeline

The training workflow in `train_model.py` follows a production-oriented lifecycle:

1. Data loading
   - Reads the customer churn dataset from `data/churn.csv`.
   - Validates the presence of the target column.

2. Data preprocessing
   - Separates features from the `Churn` target.
   - Encodes categorical variables with `LabelEncoder`.
   - Persists preprocessing metadata for future inference improvements.

3. Class imbalance analysis
   - Dataset distribution:
     - `No`: 5,174 customers
     - `Yes`: 1,869 customers
   - Imbalance ratio: approximately `2.77:1`.
   - SMOTE and class-weighted candidates are included to improve churn detection.

4. Train, validation, and test split
   - Uses stratified splitting with a fixed `random_state`.
   - Validation data is used for threshold selection and probability calibration.
   - Test data is reserved for final comparison.

5. Model training and comparison
   - Trains multiple algorithms.
   - Evaluates each model using precision, recall, F1-score, ROC-AUC, accuracy, and confusion matrix.

6. Threshold tuning
   - Compares thresholds `0.30`, `0.40`, `0.50`, and `0.60`.
   - Selects a threshold that improves churn recall while retaining reasonable precision.

7. Inference pipeline
   - Saves the selected model to `app/model/churn_model.pkl`.
   - The FastAPI app loads the saved model and serves predictions through `/predict`.

## Model Comparison

Final test-set comparison after imbalance handling, calibration, and threshold tuning:

| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| RandomForest balanced tuned | 0.30 | 0.7692 | 0.5510 | 0.7117 | 0.6211 | 0.8393 |
| RandomForest SMOTE | 0.30 | 0.7871 | 0.5848 | 0.6868 | 0.6318 | 0.8336 |
| XGBoost weighted tuned | 0.30 | 0.7635 | 0.5422 | 0.7082 | 0.6142 | 0.8309 |
| XGBoost SMOTE | 0.30 | 0.7871 | 0.5875 | 0.6690 | 0.6256 | 0.8393 |
| GradientBoosting SMOTE | 0.30 | 0.7729 | 0.5568 | 0.7153 | 0.6262 | 0.8368 |
| LogisticRegression balanced | 0.40 | 0.7966 | 0.6187 | 0.6121 | 0.6154 | 0.8400 |
| **LogisticRegression SMOTE** | **0.30** | **0.7739** | **0.5571** | **0.7295** | **0.6317** | **0.8401** |

## Final Selected Model

The final selected model is:

```text
LogisticRegression_SMOTE
Decision threshold: 0.30
```

It was selected because it produced the strongest recall-first business score while maintaining competitive F1-score and acceptable precision. The previous optimized RandomForest model achieved roughly `49%` recall; the final SMOTE-based LogisticRegression model improves recall to approximately `73%`.

That improvement matters because churn prediction is usually an intervention problem. The cost of missing a likely churner can be higher than the cost of reviewing or contacting a customer who may not churn. A lower threshold increases the number of customers flagged for retention, but it substantially reduces missed churners.

Final selected model metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.7739 |
| Precision | 0.5571 |
| Recall | 0.7295 |
| F1-score | 0.6317 |
| ROC-AUC | 0.8401 |
| Average Precision | 0.6404 |

## Confusion Matrix Analysis

Final selected model confusion matrix:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 613 | 163 |
| Actual Churn | 76 | 205 |

Interpretation:

- True positives: `205` churners correctly identified.
- False positives: `163` non-churners flagged as churn risks.
- False negatives: `76` actual churners missed by the model.
- Missed churn rate: approximately `27%` of actual churners in the test set.

Business impact:

- False positives may increase retention campaign cost because some customers are contacted unnecessarily.
- False negatives are more damaging in churn prediction because the company loses the opportunity to intervene before the customer leaves.
- The selected threshold prioritizes recall, reducing missed churners while keeping precision within a usable range.

## API Usage

### Local Setup

```bash
git clone <your-repository-url>
cd customer-churn-ml-api
python -m venv venv
```

Activate the environment:

```bash
# Windows PowerShell
venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Health of the OpenAPI schema:

```text
http://127.0.0.1:8000/openapi.json
```

## Example API Request and Response

Endpoint:

```http
POST /predict
Content-Type: application/json
```

Request body:

```json
{
  "features": [5375.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 29.85, 2505.0]
}
```

Example response:

```json
{
  "churn_prediction": true,
  "churn_probability": 0.473466686603637
}
```

The current inference contract expects a 20-value numeric feature vector in the same feature order used during training.

## Docker Setup

Build the Docker image:

```bash
docker build -t customer-churn-ml-api .
```

Run the container:

```bash
docker run --rm -p 8000:8000 customer-churn-ml-api
```

Open Swagger UI:

```text
http://localhost:8000/docs
```

## Visualizations

The training pipeline generates evaluation plots under `app/model/plots/`.

<!-- Add screenshot here: app/model/plots/confusion_matrix_logisticregression_smote.png -->

Confusion matrix heatmaps:

```text
app/model/plots/confusion_matrix_*.png
```

ROC curve:

```text
app/model/plots/roc_curve_best_model.png
```

Precision-recall curve:

```text
app/model/plots/precision_recall_curve_best_model.png
```

Feature importance:

```text
app/model/plots/feature_importance_best_model.png
```

<!-- Add combined visual dashboard screenshot here: docs/images/model-evaluation-dashboard.png -->

## Tech Stack

| Category | Tools |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Machine Learning | Scikit-learn, XGBoost, imbalanced-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Containerization | Docker |
| Documentation | Swagger / OpenAPI |
| Language | Python |

## Future Improvements

- Add a Streamlit dashboard for batch scoring and model interpretation.
- Deploy the API to AWS, Azure, GCP, Render, or Railway.
- Add CI/CD with automated linting, tests, Docker build validation, and model artifact checks.
- Track experiments with MLflow.
- Add drift monitoring for input features and prediction distributions.
- Add structured request logging and latency monitoring.
- Add raw customer JSON preprocessing to the API so clients do not need to send encoded vectors.
- Add SHAP-based model explainability.
- Add a proper model registry and versioning workflow.

## Author

Built as a production-style machine learning engineering portfolio project focused on practical API deployment, model evaluation, business-aware threshold tuning, and maintainable ML system structure.

**Author:** Gaurav  
**Project:** Customer Churn Prediction ML API  
**Focus:** Machine Learning Engineering, FastAPI, Model Optimization, Dockerized Inference
