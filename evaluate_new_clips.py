"""Evaluate the saved ESC-50 model on newly recorded WAV clips."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from extract_features_batch import FEATURE_NAMES, extract_features


PROJECT_DIR = Path(__file__).resolve().parent
TEST_CLIPS_DIR = PROJECT_DIR / "test_clips"
MODEL_PATH = PROJECT_DIR / "models" / "esc50_random_forest.joblib"
CONFIDENCE_THRESHOLD = 0.50
ABSTAIN_LABEL = "I'm not sure"


def _true_class_from_filename(path: Path, classes: list[str]) -> str:
    """Read the class prefix, allowing class names that contain underscores."""
    matches = [
        class_name
        for class_name in classes
        if path.stem == class_name or path.stem.startswith(f"{class_name}_")
    ]
    if not matches:
        expected = ", ".join(f"{class_name}_<name>.wav" for class_name in classes)
        raise ValueError(
            f"{path.name} must start with a trained class name. "
            f"Examples: {expected}"
        )
    return max(matches, key=len)


def main() -> None:
    if not TEST_CLIPS_DIR.is_dir():
        raise FileNotFoundError(f"Test-clips folder not found: {TEST_CLIPS_DIR}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("The saved model file has an unexpected format.")

    model = artifact["model"]
    feature_columns = artifact.get("feature_columns")
    if feature_columns != list(FEATURE_NAMES):
        raise ValueError(
            "The saved model's feature order does not match the existing "
            "Librosa feature extractor."
        )

    classes = [str(label) for label in artifact.get("classes", [])]
    model_classes = [str(label) for label in model.classes_]
    if sorted(classes) != sorted(model_classes):
        raise ValueError("Saved class names do not match the model's class labels.")

    wav_paths = sorted(
        path
        for path in TEST_CLIPS_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not wav_paths:
        raise FileNotFoundError(
            f"No WAV files found in {TEST_CLIPS_DIR}. "
            "Add new recordings named with their class prefix, such as dog_1.wav."
        )

    records: list[dict[str, str | float]] = []
    actual_labels: list[str] = []
    reported_predictions: list[str] = []

    for path in wav_paths:
        true_class = _true_class_from_filename(path, classes)
        values = np.asarray(extract_features(path), dtype=np.float64)
        if values.shape != (len(feature_columns),):
            raise ValueError(
                f"{path.name}: expected {len(feature_columns)} features, "
                f"got {values.size}."
            )
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name}: extracted features are non-finite.")

        input_features = pd.DataFrame([values], columns=feature_columns)
        predicted_class = str(model.predict(input_features)[0])
        probabilities = model.predict_proba(input_features)[0]
        predicted_index = model_classes.index(predicted_class)
        confidence = float(probabilities[predicted_index])
        displayed_prediction = (
            predicted_class
            if confidence >= CONFIDENCE_THRESHOLD
            else ABSTAIN_LABEL
        )

        records.append(
            {
                "file": path.name,
                "true_class": true_class,
                "predicted_class": displayed_prediction,
                "confidence": confidence,
            }
        )
        actual_labels.append(true_class)
        reported_predictions.append(displayed_prediction)

    results = pd.DataFrame.from_records(records)
    print(f"New WAV clips evaluated: {len(results)}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.0%}")
    print(
        f"{'File':<32} {'True class':<18} "
        f"{'Predicted class':<20} {'Confidence':>10}"
    )
    print("-" * 84)
    for row in results.itertuples(index=False):
        print(
            f"{row.file:<32} {row.true_class:<18} "
            f"{row.predicted_class:<20} {row.confidence:>9.1%}"
        )

    predicted_labels = classes + [ABSTAIN_LABEL]
    confusion = pd.DataFrame(
        0,
        index=pd.Index(classes, name="actual"),
        columns=pd.Index(predicted_labels, name="predicted"),
    )
    for actual, predicted in zip(actual_labels, reported_predictions):
        confusion.loc[actual, predicted] += 1

    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion.to_string())
    print("\nPrecision, recall, and F1 (using the 50% abstention threshold):")
    print(
        classification_report(
            actual_labels,
            reported_predictions,
            labels=classes,
            target_names=classes,
            digits=3,
            zero_division=0,
        )
    )
    print(
        f"Below {CONFIDENCE_THRESHOLD:.0%}, the displayed prediction is "
        f'"{ABSTAIN_LABEL}".'
    )


if __name__ == "__main__":
    main()
