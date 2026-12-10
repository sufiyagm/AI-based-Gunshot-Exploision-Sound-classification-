"""Tests for alert confirmation, cooldown, and acknowledgement records."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from src.alerts import AlertGenerator, load_detection_history, update_alert_status
from src.config import SAMPLE_RATE


def test_alert_requires_consecutive_confirmation_and_respects_cooldown(tmp_path) -> None:
    csv_path = tmp_path / "reports" / "detections.csv"
    clips_dir = tmp_path / "detections"
    generator = AlertGenerator(
        csv_path,
        clips_dir,
        confidence_threshold=0.75,
        consecutive_windows=2,
        cooldown_seconds=30,
    )
    audio = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    assert generator.consider("gunshot", 0.9, audio, now=start) is None
    first_alert = generator.consider(
        "gunshot", 0.9, audio, now=start + timedelta(seconds=1)
    )
    assert first_alert is not None
    assert generator.consider(
        "gunshot", 0.9, audio, now=start + timedelta(seconds=2)
    ) is None
    assert generator.consider(
        "gunshot", 0.9, audio, now=start + timedelta(seconds=3)
    ) is None

    history = load_detection_history(csv_path)
    assert len(history) == 1
    assert history[0]["category"] == "gunshot"
    assert sf.info(clips_dir / Path(history[0]["audio_file"]).name).samplerate == SAMPLE_RATE


def test_alert_can_be_acknowledged_and_saved_to_csv(tmp_path) -> None:
    csv_path = tmp_path / "detections.csv"
    generator = AlertGenerator(
        csv_path,
        tmp_path / "clips",
        confidence_threshold=0.75,
        consecutive_windows=1,
        cooldown_seconds=0,
    )
    alert = generator.consider(
        "explosion",
        0.88,
        np.zeros(SAMPLE_RATE * 3, dtype=np.float32),
    )
    assert alert is not None

    update_alert_status(alert["id"], "Acknowledged", csv_path)

    rows = load_detection_history(csv_path)
    assert rows[0]["status"] == "Acknowledged"
    with csv_path.open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 1


def test_sustained_event_alerts_once_until_two_clear_windows(tmp_path) -> None:
    csv_path = tmp_path / "detections.csv"
    generator = AlertGenerator(
        csv_path,
        tmp_path / "clips",
        confidence_threshold=0.7,
        consecutive_windows=2,
        cooldown_seconds=0,
    )
    audio = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    assert generator.consider("gunshot", 0.8, audio, now=start) is None
    assert generator.consider(
        "gunshot", 0.8, audio, now=start + timedelta(seconds=1)
    ) is not None
    assert generator.consider(
        "gunshot", 0.9, audio, now=start + timedelta(seconds=2)
    ) is None
    assert generator.consider(
        "gunshot", 0.9, audio, now=start + timedelta(seconds=3)
    ) is None
    assert len(load_detection_history(csv_path)) == 1

    assert generator.consider(
        "ambient", 0.9, audio, now=start + timedelta(seconds=4)
    ) is None
    assert generator.consider(
        "ambient", 0.9, audio, now=start + timedelta(seconds=5)
    ) is None
    assert generator.consider(
        "gunshot", 0.8, audio, now=start + timedelta(seconds=6)
    ) is None
    assert generator.consider(
        "gunshot", 0.8, audio, now=start + timedelta(seconds=7)
    ) is not None
    assert len(load_detection_history(csv_path)) == 2


def test_vehicle_and_ambient_never_raise_alerts(tmp_path) -> None:
    csv_path = tmp_path / "detections.csv"
    clips_dir = tmp_path / "clips"
    generator = AlertGenerator(
        csv_path,
        clips_dir,
        confidence_threshold=0.7,
        consecutive_windows=2,
    )
    audio = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)

    for category in ("vehicle", "ambient"):
        assert generator.consider(category, 0.99, audio) is None
        assert generator.consider(category, 0.99, audio) is None

    assert not csv_path.exists()
    assert not clips_dir.exists()
