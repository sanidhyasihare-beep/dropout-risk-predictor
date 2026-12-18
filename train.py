from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, BadZipFile
import io
import json

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
DATA_FILE = DATA_DIR / "student-mat.csv"
DATASET_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

FEATURES = [
    "age", "studytime", "failures", "absences",
    "Medu", "Fedu", "higher", "internet", "address",
]


def get_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists():
        print(f"Using existing dataset: {DATA_FILE}")
        return

    print("Downloading the UCI Student Performance dataset...")
    try:
        with urlopen(DATASET_URL, timeout=30) as response:
            archive_bytes = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not download the dataset. Check your internet connection "
            "or place student-mat.csv manually in data/raw/."
        ) from exc

    # Support both a CSV directly in the archive and a nested ZIP archive.
    def extract_csv(zip_bytes):
        with ZipFile(io.BytesIO(zip_bytes)) as archive:
            for member in archive.namelist():
                if member.lower().endswith("student-mat.csv"):
                    return archive.read(member)
                if member.lower().endswith(".zip"):
                    try:
                        nested = extract_csv(archive.read(member))
                        if nested is not None:
                            return nested
                    except (BadZipFile, RuntimeError):
                        continue
        return None

    csv_bytes = extract_csv(archive_bytes)
    if csv_bytes is None:
        raise RuntimeError("student-mat.csv was not found inside the UCI archive.")
    DATA_FILE.write_bytes(csv_bytes)
    print(f"Dataset saved to: {DATA_FILE}")


def prepare_data(data):
    data = data.copy()
    required = FEATURES + ["G3"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data["higher"] = data["higher"].map({"yes": 1, "no": 0})
    data["internet"] = data["internet"].map({"yes": 1, "no": 0})
    data["address"] = data["address"].map({"U": 1, "R": 0})
    if data[FEATURES].isna().any().any():
        raise ValueError("Input data contains missing or unsupported feature values.")

    X = data[FEATURES].copy()
    y = (data["G3"] < 10).astype(int)
    return X, y


def train_model(data):
    X, y = prepare_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_at_risk": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_at_risk": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_at_risk": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)),
        "total_rows": int(len(data)),
        "target_definition": "G3 < 10",
        "features": FEATURES,
        "random_state": 42,
        "probabilities_calibrated": False,
    }
    return model, metrics


def main():
    get_dataset()
    data = pd.read_csv(DATA_FILE, sep=";")
    model, metrics = train_model(data)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "risk_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nTraining complete.")
    print(json.dumps(metrics, indent=2))
    print(f"\nModel saved to: {MODEL_DIR / 'risk_model.joblib'}")


if __name__ == "__main__":
    main()
