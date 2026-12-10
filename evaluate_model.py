from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_DIR = Path(__file__).resolve().parent
TEST_CSV = PROJECT_DIR / "features" / "splits" / "esc50_test.csv"
MODEL_PATH = PROJECT_DIR / "models" / "esc50_random_forest.joblib"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_CSV = REPORT_DIR / "esc50_classification_report.csv"
MATRIX_CSV = REPORT_DIR / "esc50_confusion_matrix.csv"
MATRIX_PNG = REPORT_DIR / "esc50_confusion_matrix.png"


def main() -> None:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Test CSV not found: {TEST_CSV}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict):
        raise ValueError("The saved model file has an unexpected format.")

    required_artifact_keys = {"model", "feature_columns", "classes", "training_folds"}
    missing_keys = required_artifact_keys - set(artifact)
    if missing_keys:
        raise ValueError(
            "The saved model is missing required information: "
            + ", ".join(sorted(missing_keys))
        )

    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    classes = [str(label) for label in artifact["classes"]]
    training_folds = {int(fold) for fold in artifact["training_folds"]}

    if not feature_columns:
        raise ValueError("The saved model has no feature-column list.")
    if 5 in training_folds:
        raise ValueError("Fold 5 was listed as training data; refusing evaluation.")
    if sorted(classes) != sorted(str(label) for label in model.classes_):
        raise ValueError("Saved class names do not match the model's class labels.")

    test = pd.read_csv(TEST_CSV)
    if test.empty:
        raise ValueError("The test CSV contains no rows.")
    if "fold" not in test.columns or "category" not in test.columns:
        raise ValueError("The test CSV must contain fold and category columns.")

    folds = set(pd.to_numeric(test["fold"], errors="raise").astype(int))
    if folds != {5}:
        raise ValueError(f"Expected test data from fold 5 only; found: {sorted(folds)}")

    missing_features = set(feature_columns) - set(test.columns)
    if missing_features:
        raise ValueError(
            "The test CSV is missing model features: "
            + ", ".join(sorted(missing_features))
        )

    actual = test["category"].astype(str)
    if set(actual) != set(classes):
        raise ValueError("Test-set classes do not match the trained model classes.")

    features = test[feature_columns].apply(pd.to_numeric, errors="raise")
    if features.isna().any().any():
        raise ValueError("The test feature table contains missing values.")
    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError("The test feature table contains non-finite values.")

    predicted = model.predict(features)

    report_text = classification_report(
        actual,
        predicted,
        labels=classes,
        target_names=classes,
        digits=3,
        zero_division=0,
    )
    report_data = classification_report(
        actual,
        predicted,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=classes)
    matrix_table = pd.DataFrame(
        matrix,
        index=pd.Index(classes, name="actual"),
        columns=pd.Index(classes, name="predicted"),
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_data).transpose().to_csv(REPORT_CSV)
    matrix_table.to_csv(MATRIX_CSV)

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted class",
        ylabel="Actual class",
        title="ESC-50 Fold 5 Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            color = "white" if matrix[row_index, column_index] > threshold else "black"
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color=color,
            )

    figure.tight_layout()
    figure.savefig(MATRIX_PNG, dpi=150)
    plt.close(figure)

    print(f"Test rows evaluated: {len(test)}")
    print("Test fold: 5")
    print("\nPrecision, recall, and F1:")
    print(report_text)
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(matrix_table.to_string())
    print(f"\nSaved classification report: {REPORT_CSV}")
    print(f"Saved confusion matrix CSV: {MATRIX_CSV}")
    print(f"Saved confusion matrix image: {MATRIX_PNG}")


if __name__ == "__main__":
    main()