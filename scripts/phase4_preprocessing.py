"""Preprocess employee attrition data for model training.

This script loads the cleaned CSV, encodes categorical variables, scales numeric
features, performs feature selection using a simple correlation-based filter, and
splits the dataset into train and test sets.
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_attrition.csv"
MODEL_DIR = ROOT / "models"
PREPARED_PATH = ROOT / "data" / "processed" / "prepared_data.csv"


def load_prepared_data(path: Path) -> pd.DataFrame:
    """Load the processed dataset."""
    return pd.read_csv(path)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical features."""
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    if not numeric_features and not categorical_features:
        raise ValueError("No usable features were found after selection.")

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def select_features(X: pd.DataFrame, y: pd.Series) -> list[str]:
    """Use a simple correlation filter to keep useful numeric features."""
    numeric_subset = X.select_dtypes(include=["int64", "float64"])
    correlation_scores = numeric_subset.corrwith(y)
    selected = correlation_scores.abs().sort_values(ascending=False)
    return selected[selected > 0.05].index.tolist()


def save_artifacts(preprocessor, X_train, X_test, y_train, y_test) -> None:
    """Save the preprocessing artifacts and train/test splits."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")
    joblib.dump((X_train, X_test, y_train, y_test), MODEL_DIR / "train_test_split.joblib")


def main() -> None:
    """Run the preprocessing pipeline and save artifacts."""
    df = load_prepared_data(DATA_PATH)

    target = "Attrition"
    y = df[target].map({"Yes": 1, "No": 0})
    X = df.drop(columns=[target])

    selected_features = select_features(X, y)
    X = X[selected_features]

    preprocessor = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    prepared_df = pd.DataFrame(X_train_processed)
    prepared_df.to_csv(PREPARED_PATH, index=False)

    save_artifacts(preprocessor, X_train, X_test, y_train, y_test)

    print("Preprocessing completed successfully.")
    print(f"Prepared data saved to: {PREPARED_PATH}")
    print(f"Preprocessor saved to: {MODEL_DIR / 'preprocessor.joblib'}")
    print(f"Train/test splits saved to: {MODEL_DIR / 'train_test_split.joblib'}")


if __name__ == "__main__":
    main()
