from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_CSV = PROJECT_DIR / "features" / "splits" / "esc50_train.csv"
MODEL_PATH = PROJECT_DIR / "models" / "esc50_random_forest.joblib"

EXPECTED_CLASSES = {
    "dog",
    "rain",
    "chirping_birds",
    "engine",
    "siren",
}
NON_FEATURE_COLUMNS = {"filename", "fold", "category", "src_file"}


def main() -> None:
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_CSV}")

    table = pd.read_csv(TRAIN_CSV)
    required_columns = {"filename", "fold", "category"}
    missing_columns = required_columns - set(table.columns)
    if missing_columns:
        raise ValueError(
            "Training CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if table.empty:
        raise ValueError("The training CSV contains no rows.")
    if table["category"].isna().any():
        raise ValueError("The training CSV contains a blank category.")

    folds = set(pd.to_numeric(table["fold"], errors="raise").astype(int))
    if folds != {1, 2, 3, 4}:
        raise ValueError(
            f"Expected training folds 1–4 only; found: {sorted(folds)}"
        )

    labels = table["category"].astype(str)
    found_classes = set(labels)
    if found_classes != EXPECTED_CLASSES:
        raise ValueError(
            "Expected the five selected classes "
            f"{sorted(EXPECTED_CLASSES)}, but found {sorted(found_classes)}."
        )

    feature_columns = [
        column for column in table.columns if column not in NON_FEATURE_COLUMNS
    ]
    if len(feature_columns) != 29:
        raise ValueError(
            f"Expected 29 audio features, but found {len(feature_columns)}."
        )

    features = table[feature_columns].apply(pd.to_numeric, errors="raise")
    if features.isna().any().any():
        raise ValueError("The feature table contains missing feature values.")
    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError("The feature table contains non-finite values.")

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(features, labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "classes": sorted(found_classes),
            "training_folds": sorted(folds),
        },
        MODEL_PATH,
    )

    print(f"Training rows used: {len(table)}")
    print(f"Audio features used: {len(feature_columns)}")
    print("Classes:", ", ".join(sorted(found_classes)))
    print("Training folds:", ", ".join(str(fold) for fold in sorted(folds)))
    print(f"Saved model: {MODEL_PATH}")
    print("The held-out test data was not used; no evaluation metrics were computed.")


if __name__ == "__main__":
    main()