"""Tests for preserving an existing model before it is replaced."""

from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES
from src.train import _backup_existing_model, train_model


def test_backup_existing_model_preserves_original_file(tmp_path: Path) -> None:
    model_path = tmp_path / "sound_classifier_4class.joblib"
    original_bytes = b"existing model artifact"
    model_path.write_bytes(original_bytes)

    backup_path = _backup_existing_model(model_path)

    assert backup_path is not None
    assert backup_path != model_path
    assert backup_path.is_file()
    assert backup_path.read_bytes() == original_bytes
    assert model_path.read_bytes() == original_bytes


def test_backup_existing_model_returns_none_when_file_is_missing(
    tmp_path: Path,
) -> None:
    assert _backup_existing_model(tmp_path / "missing.joblib") is None


def test_training_uses_all_rows_without_creating_an_internal_test_split(
    tmp_path: Path,
) -> None:
    labels = np.repeat(np.asarray(CLASS_NAMES, dtype=str), 2)
    features = np.arange(len(labels) * 2, dtype=np.float32).reshape(len(labels), 2)

    bundle = train_model(features, labels, tmp_path / "model.joblib")

    assert bundle["training_clip_count"] == len(labels)
    assert sum(bundle["training_class_counts"].values()) == len(labels)
    assert "evaluation" not in bundle
    assert set(bundle["model"].classes_) == set(CLASS_NAMES)
