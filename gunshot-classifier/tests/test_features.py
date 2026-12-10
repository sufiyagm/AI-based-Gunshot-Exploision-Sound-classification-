"""Focused tests for audio feature preprocessing."""

import numpy as np
import pytest

from src.config import CLIP_SAMPLES
from src.features import (
    extract_features,
    feature_names,
    is_near_silent,
    normalize_audio,
    pad_or_trim,
)
from src.predict import predict_audio


def test_pad_or_trim_returns_fixed_length() -> None:
    short = pad_or_trim(np.ones(100, dtype=np.float32))
    long = pad_or_trim(np.ones(CLIP_SAMPLES + 100, dtype=np.float32))

    assert short.shape == (CLIP_SAMPLES,)
    assert np.all(short[100:] == 0)
    assert long.shape == (CLIP_SAMPLES,)


def test_feature_vector_is_fixed_size_and_finite() -> None:
    audio = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    audio[100:500] = np.linspace(0.0, 0.5, 400, dtype=np.float32)

    features = extract_features(audio)

    assert features.shape == (len(feature_names()),)
    assert np.isfinite(features).all()


def test_normalization_rejects_empty_audio() -> None:
    with pytest.raises(ValueError, match="empty"):
        normalize_audio(np.array([], dtype=np.float32))


def test_near_silence_is_detected_before_loudness_normalization() -> None:
    quiet_room_noise = np.full(CLIP_SAMPLES, 0.001, dtype=np.float32)
    ordinary_audio = np.full(CLIP_SAMPLES, 0.02, dtype=np.float32)

    assert is_near_silent(quiet_room_noise)
    assert not is_near_silent(ordinary_audio)


def test_prediction_skips_silence_before_calling_the_model() -> None:
    class ModelThatMustNotRun:
        def predict_proba(self, features):
            raise AssertionError("A near-silent window must not reach model inference.")

    quiet_audio = np.full(CLIP_SAMPLES, 0.001, dtype=np.float32)
    bundle = {
        "model": ModelThatMustNotRun(),
        "classes": ["gunshot", "explosion", "vehicle", "ambient"],
    }

    label, confidence, message = predict_audio(quiet_audio, bundle)

    assert label == "ambient"
    assert confidence == 0.0
    assert "skipped" in message


def test_features_resample_before_padding() -> None:
    audio_at_16khz = np.zeros(48_000, dtype=np.float32)
    audio_at_16khz[8_000:8_500] = 0.5

    features = extract_features(audio_at_16khz, sample_rate=16_000)

    assert features.shape == (len(feature_names()),)
    assert np.isfinite(features).all()
