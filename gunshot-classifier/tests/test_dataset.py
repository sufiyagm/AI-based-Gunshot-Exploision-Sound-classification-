"""Focused tests for audio dataset folder loading."""

import logging

import numpy as np
import soundfile as sf

from src.config import SAMPLE_RATE
from src.dataset import load_dataset


def test_loader_extracts_clips_and_warns_for_corrupt_files(tmp_path, caplog) -> None:
    for class_name in ("gunshot", "explosion", "vehicle", "ambient"):
        folder = tmp_path / class_name
        folder.mkdir()
        audio = np.zeros(SAMPLE_RATE // 5, dtype=np.float32)
        audio[SAMPLE_RATE // 20 : SAMPLE_RATE // 10] = 0.4
        sf.write(folder / "sample.wav", audio, SAMPLE_RATE)
    (tmp_path / "gunshot" / "broken.wav").write_bytes(b"not a wave file")

    with caplog.at_level(logging.WARNING):
        features, labels = load_dataset(tmp_path)

    assert features.shape[0] == 4
    assert set(labels) == {"gunshot", "explosion", "vehicle", "ambient"}
    assert "Skipping unreadable audio file" in caplog.text


def test_demo_dataset_includes_all_four_classes() -> None:
    from src.dataset import make_demo_dataset

    _, labels = make_demo_dataset(clips_per_class=1)

    assert set(labels) == {"gunshot", "explosion", "vehicle", "ambient"}
