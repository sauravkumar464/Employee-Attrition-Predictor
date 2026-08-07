"""Train and compare multiple machine learning models for employee attrition prediction."""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_attrition.csv"
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "reports" / "phase5_model_results.md"


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the dataset and separate the target column."""
    df = pd.read_csv(path)
    X = df.drop(columns=["Attrition"])
    y = df["Attrition"].map({"Yes": 1, "No": 0})
    return X, y


def load_preprocessed_features() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed feature matrix and train/test splits from disk."""
    X_train, X_test, y_train, y_test = joblib.load(MODEL_DIR / "train_test_split.joblib")
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    return X_train_processed, X_test_processed, y_train, y_test


def build_models() -> list[tuple[str, object]]:
    """Create the machine learning model objects."""
    return [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=150, random_state=42)),
        ("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)),
    ]


def evaluate_models(models: list[tuple[str, object]], X_train, X_test, y_train, y_test) -> list[dict]:
    """Train each model, evaluate metrics, and return results."""
    results = []
    for name, model in models:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        result = {
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1 Score": round(f1_score(y_test, y_pred), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_pred), 4),
        }
        results.append(result)
    return results


def save_best_model(results: list[dict], models: list[tuple[str, object]], X_train, y_train) -> None:
    """Train the best model again and save it to disk."""
    best_name = max(results, key=lambda item: item["ROC-AUC"])["Model"]
    best_model = next(model for name, model in models if name == best_name)
    best_model.fit(X_train, y_train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    joblib.dump({"model_name": best_name}, MODEL_DIR / "best_model_info.joblib")


def write_report(results: list[dict]) -> None:
    """Write a markdown report with the model comparison table."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 5: Machine Learning Model Results",
        "",
        "## Model Comparison",
        "",
        "| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        lines.append(
            f"| {row['Model']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1 Score']:.4f} | {row['ROC-AUC']:.4f} |"
        )
    lines.extend([
        "",
        "## Best Model",
        "",
        "The best model is selected based on ROC-AUC, which is a strong metric for classification performance.",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run the full modeling workflow."""
    X_train_processed, X_test_processed, y_train, y_test = load_preprocessed_features()

    models = build_models()
    results = evaluate_models(models, X_train_processed, X_test_processed, y_train, y_test)
    save_best_model(results, models, X_train_processed, y_train)
    write_report(results)

    print("Model training completed successfully.")
    print(f"Results saved to: {REPORT_PATH}")
    print(f"Best model saved to: {MODEL_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
