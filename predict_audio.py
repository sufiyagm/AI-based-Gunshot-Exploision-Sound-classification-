import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from extract_features_batch import FEATURE_NAMES, extract_features


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "esc50_random_forest.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify one audio file using the trained ESC-50 model."
    )
    parser.add_argument(
        "audio_file",
        type=Path,
        help="Path to an audio file to classify.",
    )
    args = parser.parse_args()

    if not args.audio_file.is_file():
        raise FileNotFoundError(f"Audio file not found: {args.audio_file}")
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

    values = np.asarray(extract_features(args.audio_file), dtype=np.float64)
    if values.shape != (len(feature_columns),):
        raise ValueError(
            f"Expected {len(feature_columns)} features, got {values.size}."
        )
    if not np.isfinite(values).all():
        raise ValueError("Extracted features contain non-finite values.")

    input_features = pd.DataFrame([values], columns=feature_columns)
    predicted_class = str(model.predict(input_features)[0])
    probabilities = model.predict_proba(input_features)[0]
    model_classes = [str(label) for label in model.classes_]
    predicted_index = model_classes.index(predicted_class)
    model_score = float(probabilities[predicted_index])

    print(f"Audio file: {args.audio_file}")
    print(f"Predicted class: {predicted_class}")
    print(f"Model score (not a calibrated probability): {model_score:.1%}")
    print("Scores by class:")
    for class_name, score in sorted(
        zip(model_classes, probabilities),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"  {class_name}: {score:.1%}")


if __name__ == "__main__":
    main()