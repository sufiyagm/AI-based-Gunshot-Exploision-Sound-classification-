"""Tests for background capture and Stop behavior without using a real microphone."""

import threading
import time

import numpy as np

import src.live as live_module
from src.config import (
    ALERT_CONFIDENCE_THRESHOLD,
    ALERT_CONSECUTIVE_WINDOWS,
    ALERT_COOLDOWN_SECONDS,
    CLASS_NAMES,
    LIVE_MODEL_PATH,
    SAMPLE_RATE,
)
from src.live import LiveMonitor


class FakeInputStream:
    """Small test double that lets the test provide microphone callback blocks."""

    def __init__(self, **kwargs) -> None:
        self.callback = kwargs["callback"]
        self.stopped = False

    def start(self) -> None:
        return None

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        return None

    def emit(self, block: np.ndarray) -> None:
        self.callback(block, len(block), None, None)


def test_cli_defaults_to_ambient1200_live_model() -> None:
    args = live_module.build_parser().parse_args([])

    assert args.model == LIVE_MODEL_PATH


def test_monitor_applies_slider_threshold_and_default_alert_policy(tmp_path) -> None:
    monitor = LiveMonitor(
        {"classes": list(CLASS_NAMES)},
        csv_path=tmp_path / "detections.csv",
        confidence_threshold=0.82,
    )

    assert monitor._alert_generator.confidence_threshold == 0.82
    assert monitor._alert_generator.consecutive_windows == ALERT_CONSECUTIVE_WINDOWS == 2
    assert monitor._alert_generator.cooldown.total_seconds() == ALERT_COOLDOWN_SECONDS == 10
    assert ALERT_CONFIDENCE_THRESHOLD == 0.7


def test_monitor_uses_worker_and_stop_prevents_additional_predictions(
    tmp_path,
    monkeypatch,
) -> None:
    prediction_finished = threading.Event()
    prediction_calls = []

    def fake_predict(audio, model_bundle, sample_rate):
        prediction_calls.append((audio.size, sample_rate))
        prediction_finished.set()
        return "ambient", 0.9, "test result"

    monkeypatch.setattr(live_module.sd, "InputStream", FakeInputStream)
    monkeypatch.setattr(live_module, "predict_audio", fake_predict)
    monitor = LiveMonitor(
        {"classes": list(CLASS_NAMES)},
        device=0,
        csv_path=tmp_path / "detections.csv",
        clips_dir=tmp_path / "clips",
    )
    monitor.start()
    stream = monitor._stream
    assert isinstance(stream, FakeInputStream)

    block = np.full((SAMPLE_RATE, 1), 0.02, dtype=np.float32)
    for _ in range(3):
        stream.emit(block)
    assert prediction_finished.wait(timeout=3)
    deadline = time.monotonic() + 3
    while monitor.snapshot()["processed_windows"] == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    monitor.stop()
    calls_at_stop = len(prediction_calls)
    time.sleep(0.25)

    snapshot = monitor.snapshot()
    assert calls_at_stop == 1
    assert len(prediction_calls) == calls_at_stop
    assert prediction_calls[0] == (SAMPLE_RATE * 3, SAMPLE_RATE)
    assert snapshot["processed_windows"] == 1
    assert snapshot["classification"] == "ambient"
    assert not snapshot["active"]
    assert stream.stopped
