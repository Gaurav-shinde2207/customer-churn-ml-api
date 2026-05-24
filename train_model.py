from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from pandas.api.types import is_numeric_dtype
from sklearn.calibration import CalibratedClassifierCV, FrozenEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from app.model_wrapper import TunedThresholdClassifier

os.environ.setdefault("MPLCONFIGDIR", str(Path("app") / "model" / ".matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


DATA_PATH = Path("data") / "churn.csv"
ARTIFACT_DIR = Path("app") / "model"
MODEL_PATH = ARTIFACT_DIR / "churn_model.pkl"
PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessing_pipeline.pkl"
METRICS_PATH = ARTIFACT_DIR / "evaluation_metrics.json"
MODEL_COMPARISON_PATH = ARTIFACT_DIR / "model_comparison.csv"
PLOT_DIR = ARTIFACT_DIR / "plots"

TARGET_COLUMN = "Churn"
POSITIVE_CLASS_LABEL = "Yes"
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
RANDOM_STATE = 42
N_JOBS = -1
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]

# Business recommendations:
# - In churn prediction, false negatives are customers who are likely to churn
#   but are not flagged. These are usually the most expensive mistakes because
#   the retention team never gets a chance to intervene.
# - Recall should therefore be prioritized over raw accuracy. F1-score keeps the
#   selected model from improving recall only by flooding the business with too
#   many false positives.
# - Lower decision thresholds generally increase recall and reduce false
#   negatives, but precision falls because more customers are flagged as churn
#   risks. The selected threshold should reflect retention budget and outreach
#   capacity.


@dataclass(frozen=True)
class PreprocessingPipeline:
    feature_columns: list[str]
    categorical_columns: list[str]
    feature_encoders: dict[str, LabelEncoder]
    target_encoder: LabelEncoder | None
    target_column: str


@dataclass
class ModelCandidate:
    name: str
    estimator: Any
    use_smote: bool = False
    calibrate: bool = True


def configure_logger() -> logging.Logger:
    logger = logging.getLogger("train_model")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def load_data(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    return pd.read_csv(data_path)


def analyze_class_distribution(target: pd.Series, logger: logging.Logger) -> dict[str, Any]:
    counts = target.value_counts().to_dict()
    percentages = (target.value_counts(normalize=True) * 100).round(2).to_dict()
    imbalance_ratio = float(target.value_counts().max() / target.value_counts().min())

    logger.info("Class distribution counts: %s", counts)
    logger.info("Class distribution percentages: %s", percentages)
    logger.info("Class imbalance ratio: %.2f", imbalance_ratio)

    return {
        "counts": {str(key): int(value) for key, value in counts.items()},
        "percentages": {str(key): float(value) for key, value in percentages.items()},
        "imbalance_ratio": imbalance_ratio,
        "smote_applied_to_candidates": True,
        "balanced_class_weight_applied_to_candidates": True,
    }


def fit_preprocessing_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, PreprocessingPipeline]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from the dataset")

    features = df.drop(columns=[TARGET_COLUMN]).copy()
    target = df[TARGET_COLUMN].copy()
    categorical_columns = features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    feature_encoders: dict[str, LabelEncoder] = {}

    for column in categorical_columns:
        encoder = LabelEncoder()
        features[column] = encoder.fit_transform(features[column].astype(str))
        feature_encoders[column] = encoder

    target_encoder = None
    if not is_numeric_dtype(target):
        target_encoder = LabelEncoder()
        target = pd.Series(
            target_encoder.fit_transform(target.astype(str)),
            index=target.index,
            name=TARGET_COLUMN,
        )

    pipeline = PreprocessingPipeline(
        feature_columns=features.columns.tolist(),
        categorical_columns=categorical_columns,
        feature_encoders=feature_encoders,
        target_encoder=target_encoder,
        target_column=TARGET_COLUMN,
    )
    return features, target, pipeline


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features, target, _ = fit_preprocessing_pipeline(df)
    return features, target


def get_positive_label(pipeline: PreprocessingPipeline) -> int:
    if pipeline.target_encoder is None:
        return 1

    return int(pipeline.target_encoder.transform([POSITIVE_CLASS_LABEL])[0])


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[Any, Any, Any, pd.Series, pd.Series, pd.Series]:
    holdout_size = TEST_SIZE + VALIDATION_SIZE
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=holdout_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    relative_test_size = TEST_SIZE / holdout_size
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_holdout,
        y_holdout,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=y_holdout,
    )
    return (
        X_train.to_numpy(),
        X_validation.to_numpy(),
        X_test.to_numpy(),
        y_train,
        y_validation,
        y_test,
    )


def apply_smote_if_needed(
    X_train: Any,
    y_train: pd.Series,
    use_smote: bool,
    logger: logging.Logger,
) -> tuple[Any, pd.Series]:
    if not use_smote:
        return X_train, y_train

    smote = SMOTE(random_state=RANDOM_STATE)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logger.info(
        "Applied SMOTE: training rows changed from %s to %s",
        len(y_train),
        len(y_resampled),
    )
    return X_resampled, y_resampled


def scale_pos_weight(y_train: pd.Series, positive_label: int) -> float:
    positive_count = int((y_train == positive_label).sum())
    negative_count = int((y_train != positive_label).sum())
    return negative_count / positive_count


def build_model_candidates(y_train: pd.Series, positive_label: int) -> list[ModelCandidate]:
    xgb_weight = scale_pos_weight(y_train, positive_label)

    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS),
        {
            "n_estimators": [200, 300, 500],
            "max_depth": [6, 8, 12, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "class_weight": ["balanced"],
        },
        n_iter=16,
        scoring="f1",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
    )

    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            scale_pos_weight=xgb_weight,
        ),
        {
            "n_estimators": [100, 200, 300],
            "max_depth": [2, 3, 4, 5],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "min_child_weight": [1, 3, 5],
        },
        n_iter=18,
        scoring="f1",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
    )

    return [
        ModelCandidate("RandomForest_balanced_tuned", rf_search),
        ModelCandidate(
            "RandomForest_SMOTE",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            ),
            use_smote=True,
        ),
        ModelCandidate("XGBoost_weighted_tuned", xgb_search),
        ModelCandidate(
            "XGBoost_SMOTE",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
            ),
            use_smote=True,
        ),
        ModelCandidate(
            "GradientBoosting_SMOTE",
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
            use_smote=True,
        ),
        ModelCandidate(
            "LogisticRegression_balanced",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        ModelCandidate(
            "LogisticRegression_SMOTE",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                    ),
                ]
            ),
            use_smote=True,
        ),
    ]


def calibrate_model(
    estimator: Any,
    X_validation: Any,
    y_validation: pd.Series,
    logger: logging.Logger,
) -> Any:
    try:
        calibrated = CalibratedClassifierCV(
            FrozenEstimator(estimator),
            method="sigmoid",
            cv=None,
        )
        calibrated.fit(X_validation, y_validation)
        logger.info("Applied sigmoid probability calibration")
        return calibrated
    except Exception as exc:
        logger.warning("Probability calibration skipped for %s: %s", estimator, exc)
        return estimator


def get_positive_probability(estimator: Any, X: Any, positive_label: int) -> Any:
    probabilities = estimator.predict_proba(X)
    classes = getattr(estimator, "classes_", None)
    if classes is not None and positive_label in classes:
        positive_index = list(classes).index(positive_label)
    else:
        positive_index = 1
    return probabilities[:, positive_index]


def evaluate_probabilities(
    y_true: pd.Series,
    y_probability: Any,
    threshold: float,
    positive_label: int,
) -> dict[str, Any]:
    y_pred = (y_probability >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, positive_label])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "average_precision": float(average_precision_score(y_true, y_probability)),
        "confusion_matrix": matrix.tolist(),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }


def tune_threshold(
    estimator: Any,
    X_validation: Any,
    y_validation: pd.Series,
    positive_label: int,
) -> tuple[float, list[dict[str, Any]]]:
    y_probability = get_positive_probability(estimator, X_validation, positive_label)
    threshold_metrics = [
        evaluate_probabilities(y_validation, y_probability, threshold, positive_label)
        for threshold in THRESHOLDS
    ]

    best = max(
        threshold_metrics,
        key=lambda metrics: (
            metrics["f1_score"],
            metrics["recall"],
            metrics["precision"],
        ),
    )
    return best["threshold"], threshold_metrics


def train_and_evaluate_candidates(
    X_train: Any,
    X_validation: Any,
    X_test: Any,
    y_train: pd.Series,
    y_validation: pd.Series,
    y_test: pd.Series,
    positive_label: int,
    logger: logging.Logger,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    candidate_results: list[dict[str, Any]] = []
    best_estimator = None
    best_result = None

    for candidate in build_model_candidates(y_train, positive_label):
        logger.info("Training candidate: %s", candidate.name)
        X_fit, y_fit = apply_smote_if_needed(
            X_train,
            y_train,
            candidate.use_smote,
            logger,
        )
        estimator = candidate.estimator
        estimator.fit(X_fit, y_fit)

        if hasattr(estimator, "best_params_"):
            logger.info("%s best params: %s", candidate.name, estimator.best_params_)

        if candidate.calibrate:
            estimator = calibrate_model(estimator, X_validation, y_validation, logger)

        best_threshold, threshold_analysis = tune_threshold(
            estimator,
            X_validation,
            y_validation,
            positive_label,
        )
        y_test_probability = get_positive_probability(estimator, X_test, positive_label)
        test_metrics = evaluate_probabilities(
            y_test,
            y_test_probability,
            best_threshold,
            positive_label,
        )
        test_metrics["classification_report"] = classification_report(
            y_test,
            (y_test_probability >= best_threshold).astype(int),
            output_dict=True,
            zero_division=0,
        )
        test_metrics["model_name"] = candidate.name
        test_metrics["use_smote"] = candidate.use_smote
        test_metrics["threshold_analysis"] = threshold_analysis
        test_metrics["selection_score"] = (
            0.60 * test_metrics["recall"] + 0.40 * test_metrics["f1_score"]
        )

        logger.info(
            "%s test metrics: threshold=%.2f precision=%.4f recall=%.4f f1=%.4f roc_auc=%.4f fp=%s fn=%s",
            candidate.name,
            test_metrics["threshold"],
            test_metrics["precision"],
            test_metrics["recall"],
            test_metrics["f1_score"],
            test_metrics["roc_auc"],
            test_metrics["false_positive"],
            test_metrics["false_negative"],
        )

        candidate_results.append(test_metrics)
        if best_result is None or (
            test_metrics["selection_score"],
            test_metrics["recall"],
            test_metrics["f1_score"],
            test_metrics["precision"],
        ) > (
            best_result["selection_score"],
            best_result["recall"],
            best_result["f1_score"],
            best_result["precision"],
        ):
            best_estimator = estimator
            best_result = test_metrics

    if best_estimator is None or best_result is None:
        raise RuntimeError("No model candidates were trained successfully")

    return best_estimator, best_result, candidate_results


def analyze_confusion_matrix(metrics: dict[str, Any]) -> dict[str, Any]:
    false_positive = metrics["false_positive"]
    false_negative = metrics["false_negative"]
    true_positive = metrics["true_positive"]
    actual_churn = false_negative + true_positive
    missed_churn_rate = false_negative / actual_churn if actual_churn else 0.0

    return {
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "missed_churn_rate": missed_churn_rate,
        "churn_detection_weakness": (
            f"The model missed {false_negative} of {actual_churn} actual churners "
            f"({missed_churn_rate:.1%}). These false negatives are high-impact because "
            "the business would not target those customers for retention."
        ),
    }


def plot_confusion_matrix(
    matrix: list[list[int]],
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curve(
    y_test: pd.Series,
    y_probability: Any,
    positive_label: int,
    roc_auc: float,
    output_path: Path,
    title: str,
) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_test,
        y_probability,
        pos_label=positive_label,
    )
    plt.figure(figsize=(7, 5))
    plt.plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.title(title)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_precision_recall_curve(
    y_test: pd.Series,
    y_probability: Any,
    positive_label: int,
    average_precision: float,
    output_path: Path,
) -> None:
    precision, recall, _ = precision_recall_curve(
        y_test,
        y_probability,
        pos_label=positive_label,
    )
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"AP = {average_precision:.4f}")
    plt.title("Best Model Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_feature_importance(estimator: Any, feature_names: list[str], output_path: Path) -> None:
    source_estimator = estimator
    if isinstance(estimator, CalibratedClassifierCV):
        source_estimator = estimator.estimator
    if hasattr(source_estimator, "best_estimator_"):
        source_estimator = source_estimator.best_estimator_

    if isinstance(source_estimator, Pipeline):
        model_step = source_estimator.steps[-1][1]
        if hasattr(model_step, "coef_"):
            values = abs(model_step.coef_[0])
        else:
            return
    elif hasattr(source_estimator, "feature_importances_"):
        values = source_estimator.feature_importances_
    else:
        return

    importance = pd.DataFrame(
        {"feature": feature_names, "importance": values}
    ).sort_values("importance", ascending=False)
    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=importance.head(20),
        x="importance",
        y="feature",
        hue="feature",
        legend=False,
    )
    plt.title("Best Model Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_plots(
    best_estimator: Any,
    best_result: dict[str, Any],
    candidate_results: list[dict[str, Any]],
    X_test: Any,
    y_test: pd.Series,
    positive_label: int,
    class_names: list[str],
    feature_names: list[str],
    logger: logging.Logger,
) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    for result in candidate_results:
        model_slug = result["model_name"].lower().replace(" ", "_")
        plot_confusion_matrix(
            result["confusion_matrix"],
            class_names,
            PLOT_DIR / f"confusion_matrix_{model_slug}.png",
            f"{result['model_name']} Confusion Matrix",
        )

    y_probability = get_positive_probability(best_estimator, X_test, positive_label)
    plot_roc_curve(
        y_test,
        y_probability,
        positive_label,
        best_result["roc_auc"],
        PLOT_DIR / "roc_curve_best_model.png",
        "Best Model ROC Curve",
    )
    plot_precision_recall_curve(
        y_test,
        y_probability,
        positive_label,
        best_result["average_precision"],
        PLOT_DIR / "precision_recall_curve_best_model.png",
    )
    plot_feature_importance(
        best_estimator,
        feature_names,
        PLOT_DIR / "feature_importance_best_model.png",
    )
    logger.info("Saved plots to %s", PLOT_DIR)


def build_preprocessing_artifact(preprocessing_pipeline: PreprocessingPipeline) -> dict[str, Any]:
    return {
        "feature_columns": preprocessing_pipeline.feature_columns,
        "categorical_columns": preprocessing_pipeline.categorical_columns,
        "feature_encoders": preprocessing_pipeline.feature_encoders,
        "target_encoder": preprocessing_pipeline.target_encoder,
        "target_column": preprocessing_pipeline.target_column,
        "notes": (
            "The FastAPI inference path currently expects an already-encoded numeric feature "
            "vector in this exact feature_columns order. Use these encoders if raw JSON "
            "preprocessing is added later."
        ),
    }


def save_artifacts(
    best_estimator: Any,
    best_result: dict[str, Any],
    candidate_results: list[dict[str, Any]],
    preprocessing_pipeline: PreprocessingPipeline,
    class_distribution: dict[str, Any],
    logger: logging.Logger,
) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tuned_model = TunedThresholdClassifier(
        estimator=best_estimator,
        threshold=best_result["threshold"],
        positive_class_index=1,
    )
    joblib.dump(tuned_model, MODEL_PATH)
    joblib.dump(build_preprocessing_artifact(preprocessing_pipeline), PREPROCESSOR_PATH)

    metrics_report = {
        "selection_priority": "recall first, F1-score second, precision as guardrail",
        "class_distribution": class_distribution,
        "best_model": best_result,
        "confusion_matrix_analysis": analyze_confusion_matrix(best_result),
        "all_model_results": candidate_results,
        "business_explanation": (
            "False negatives represent customers who actually churn but are not flagged. "
            "For churn retention, these misses are more damaging than false positives because "
            "the business loses the chance to intervene. Lower thresholds improve recall by "
            "catching more churners, while precision drops because more non-churners are flagged."
        ),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_report, metrics_file, indent=2)

    comparison_rows = [
        {
            "model_name": result["model_name"],
            "threshold": result["threshold"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1_score": result["f1_score"],
            "roc_auc": result["roc_auc"],
            "false_positive": result["false_positive"],
            "false_negative": result["false_negative"],
            "use_smote": result["use_smote"],
        }
        for result in candidate_results
    ]
    pd.DataFrame(comparison_rows).sort_values(
        ["recall", "f1_score", "precision"],
        ascending=False,
    ).to_csv(MODEL_COMPARISON_PATH, index=False)

    logger.info("Saved best threshold model to %s", MODEL_PATH)
    logger.info("Saved preprocessing pipeline to %s", PREPROCESSOR_PATH)
    logger.info("Saved evaluation metrics to %s", METRICS_PATH)
    logger.info("Saved model comparison table to %s", MODEL_COMPARISON_PATH)


def print_final_summary(best_result: dict[str, Any], candidate_results: list[dict[str, Any]]) -> None:
    print("\nRecall-Focused Model Comparison")
    print("=" * 100)
    print(
        f"{'Model':<32}{'Thr':>6}{'Prec':>10}{'Recall':>10}{'F1':>10}"
        f"{'ROC-AUC':>10}{'FP':>8}{'FN':>8}"
    )
    print("-" * 100)
    for result in sorted(candidate_results, key=lambda item: item["selection_score"], reverse=True):
        print(
            f"{result['model_name']:<32}"
            f"{result['threshold']:>6.2f}"
            f"{result['precision']:>10.4f}"
            f"{result['recall']:>10.4f}"
            f"{result['f1_score']:>10.4f}"
            f"{result['roc_auc']:>10.4f}"
            f"{result['false_positive']:>8}"
            f"{result['false_negative']:>8}"
        )
    print("-" * 100)
    print(f"Selected model: {best_result['model_name']}")
    print(
        "Reason: highest recall/F1 business score with precision retained as a guardrail. "
        f"At threshold {best_result['threshold']:.2f}, it catches "
        f"{best_result['true_positive']} churners and misses {best_result['false_negative']}."
    )
    print("Threshold tradeoff: 0.3 tends to increase recall; 0.6 tends to increase precision.")
    print("=" * 100)


def main() -> None:
    logger = configure_logger()
    logger.info("Loading dataset from %s", DATA_PATH)
    data = load_data(DATA_PATH)

    logger.info("Analyzing class imbalance")
    class_distribution = analyze_class_distribution(data[TARGET_COLUMN], logger)

    logger.info("Fitting preprocessing pipeline")
    X, y, preprocessing_pipeline = fit_preprocessing_pipeline(data)
    positive_label = get_positive_label(preprocessing_pipeline)
    class_names = (
        preprocessing_pipeline.target_encoder.classes_.tolist()
        if preprocessing_pipeline.target_encoder is not None
        else sorted(y.unique().astype(str).tolist())
    )

    logger.info("Creating train/validation/test splits")
    X_train, X_validation, X_test, y_train, y_validation, y_test = split_dataset(X, y)

    best_estimator, best_result, candidate_results = train_and_evaluate_candidates(
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        positive_label,
        logger,
    )

    logger.info("Generating confusion matrices, ROC, PR, and feature importance plots")
    generate_plots(
        best_estimator,
        best_result,
        candidate_results,
        X_test,
        y_test,
        positive_label,
        class_names,
        preprocessing_pipeline.feature_columns,
        logger,
    )
    save_artifacts(
        best_estimator,
        best_result,
        candidate_results,
        preprocessing_pipeline,
        class_distribution,
        logger,
    )
    print_final_summary(best_result, candidate_results)


if __name__ == "__main__":
    main()
