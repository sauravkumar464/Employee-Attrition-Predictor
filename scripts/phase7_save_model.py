"""Save the trained model and preprocessing artifacts with joblib."""

from pathlib import Path
import joblib
import os

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def save_artifacts() -> None:
    """Ensure the model and supporting files are stored in the models directory."""
    if not (MODEL_DIR / "best_model.joblib").exists():
        raise FileNotFoundError("Best model file not found. Train the model first.")

    if not (MODEL_DIR / "preprocessor.joblib").exists():
        raise FileNotFoundError("Preprocessor file not found. Run preprocessing first.")

    # Create a lightweight metadata file describing the saved artifacts.
    metadata = {
        "model_file": "best_model.joblib",
        "preprocessor_file": "preprocessor.joblib",
        "train_test_split_file": "train_test_split.joblib",
        "purpose": "Employee attrition prediction",
    }
    joblib.dump(metadata, MODEL_DIR / "model_metadata.joblib")

    print("Model artifacts saved successfully.")
    print(f"Artifacts stored in: {MODEL_DIR}")


if __name__ == "__main__":
    save_artifacts()
