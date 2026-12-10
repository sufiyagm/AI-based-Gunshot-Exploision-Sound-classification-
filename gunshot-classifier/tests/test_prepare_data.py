"""Tests for class mapping and source-level train/test separation."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from src.config import SAMPLE_RATE
from src.prepare_data import (
    _balanced_quotas,
    collect_esc50_records,
    collect_explosion_records,
    collect_sesa_records,
    collect_urbansound_records,
    prepare_records,
    print_counts,
    segment_audio,
    split_source_files,
)


def _write_tone(path: Path, seconds: float = 1.0, frequency: float = 220.0) -> None:
    """Create a small non-silent WAV fixture for the preparation tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_count = int(SAMPLE_RATE * seconds)
    time = np.arange(sample_count, dtype=np.float32) / SAMPLE_RATE
    audio = (0.15 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)
    sf.write(path, audio, SAMPLE_RATE)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    """Write tiny dataset metadata files matching the original dataset schemas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_long_audio_window_is_centered_on_its_loudest_rms_peak() -> None:
    sample_count = SAMPLE_RATE * 9
    time = np.arange(sample_count, dtype=np.float32) / SAMPLE_RATE
    audio = (0.001 * np.sin(2 * np.pi * 90 * time)).astype(np.float32)
    burst_start = SAMPLE_RATE * 7
    burst_length = SAMPLE_RATE // 10
    audio[burst_start : burst_start + burst_length] += np.linspace(
        -0.8, 0.8, burst_length, dtype=np.float32
    )

    window = segment_audio(audio, max_windows=1)[0]
    peak_position_seconds = np.argmax(np.abs(window)) / SAMPLE_RATE

    assert 1.3 <= peak_position_seconds <= 1.7


def test_source_split_and_dataset_mapping_do_not_leak_segments(
    tmp_path: Path,
    capsys,
) -> None:
    urbansound_root = tmp_path / "UrbanSound8K"
    urban_rows = [
        {"class": "gun_shot", "fold": 1, "slice_file_name": "gun_a.wav"},
        {"class": "siren", "fold": 10, "slice_file_name": "siren_z.wav"},
    ]
    for row in urban_rows:
        _write_tone(
            urbansound_root
            / "audio"
            / f"fold{row['fold']}"
            / str(row["slice_file_name"])
        )
    _write_csv(
        urbansound_root / "metadata" / "UrbanSound8K.csv",
        ["class", "fold", "slice_file_name"],
        urban_rows,
    )

    esc50_root = tmp_path / "ESC-50"
    esc_rows = [
        {"category": "engine", "fold": 4, "filename": "engine_a.wav"},
        {"category": "fireworks", "fold": 5, "filename": "fireworks_z.wav"},
    ]
    for row in esc_rows:
        _write_tone(esc50_root / "audio" / str(row["filename"]))
    _write_csv(
        esc50_root / "meta" / "esc50.csv",
        ["category", "fold", "filename"],
        esc_rows,
    )

    explosion_root = tmp_path / "data_raw" / "explosion"
    explosion_files = []
    for index in range(5):
        source = explosion_root / f"source_{index}.wav"
        _write_tone(source, seconds=7.0, frequency=100.0 + index * 20)
        explosion_files.append(source)

    train_sources, test_sources = split_source_files(explosion_files, seed=17)
    repeated_train, repeated_test = split_source_files(explosion_files, seed=17)
    assert train_sources == repeated_train
    assert test_sources == repeated_test
    assert set(train_sources).isdisjoint(test_sources)
    assert len(test_sources) == 1

    records = (
        collect_urbansound_records(urbansound_root)
        + collect_esc50_records(esc50_root)
        + collect_explosion_records(explosion_root, seed=17)
    )
    record_splits: dict[Path, set[str]] = defaultdict(set)
    for record in records:
        record_splits[record.source_path].add(record.split)
    assert all(len(splits) == 1 for splits in record_splits.values())

    train_dir = tmp_path / "prepared" / "data"
    test_dir = tmp_path / "prepared" / "data_test"
    dry_train_dir = tmp_path / "dry-run" / "data"
    dry_test_dir = tmp_path / "dry-run" / "data_test"
    dry_counts = prepare_records(
        records,
        data_dir=dry_train_dir,
        data_test_dir=dry_test_dir,
        max_per_class=3,
        max_windows_per_file=2,
        seed=17,
        dry_run=True,
    )
    assert dry_counts["train"]["gunshot"] == 1
    assert (
        dry_counts["train"]["explosion"] + dry_counts["test"]["explosion"]
        <= 3
    )
    assert "Would save [test/ambient]" in capsys.readouterr().out
    assert not dry_train_dir.exists()
    assert not dry_test_dir.exists()

    counts = prepare_records(
        records,
        data_dir=train_dir,
        data_test_dir=test_dir,
        max_windows_per_file=2,
        seed=17,
    )

    assert counts["train"]["gunshot"] == 1
    assert counts["test"]["ambient"] == 2
    assert counts["train"]["vehicle"] == 1
    assert counts["train"]["explosion"] > 0
    assert counts["test"]["explosion"] > 0
    assert len(list((train_dir / "gunshot").glob("urbansound_*.wav"))) == 1
    assert len(list((test_dir / "vehicle").glob("*.wav"))) == 0

    explosion_output_splits: dict[str, set[str]] = defaultdict(set)
    for split, root in (("train", train_dir), ("test", test_dir)):
        for path in (root / "explosion").glob("explosion_*.wav"):
            source_name = path.name.split("_segment", maxsplit=1)[0]
            explosion_output_splits[source_name].add(split)
            assert sf.info(path).samplerate == SAMPLE_RATE
        for path in (root / "ambient").glob("esc50_*.wav"):
            assert sf.info(path).samplerate == SAMPLE_RATE
        for path in (root / "vehicle").glob("esc50_*.wav"):
            assert sf.info(path).samplerate == SAMPLE_RATE
    assert all(len(splits) == 1 for splits in explosion_output_splits.values())


def test_esc50_dog_and_siren_map_to_ambient(tmp_path: Path) -> None:
    esc50_root = tmp_path / "ESC-50"
    rows = [
        {"category": "dog", "fold": 1, "filename": "dog.wav"},
        {"category": "siren", "fold": 5, "filename": "siren.wav"},
    ]
    for row in rows:
        _write_tone(esc50_root / "audio" / str(row["filename"]))
    _write_csv(
        esc50_root / "meta" / "esc50.csv",
        ["category", "fold", "filename"],
        rows,
    )

    records = collect_esc50_records(esc50_root)

    assert [(record.class_name, record.split) for record in records] == [
        ("ambient", "train"),
        ("ambient", "test"),
    ]


def test_sesa_mapping_preserves_its_original_train_test_split(
    tmp_path: Path,
) -> None:
    sesa_root = tmp_path / "SESA"
    expected = {
        ("casual", "ambient", "train"),
        ("explosion", "explosion", "train"),
        ("gunshot", "gunshot", "train"),
        ("siren", "ambient", "train"),
        ("casual", "ambient", "test"),
        ("explosion", "explosion", "test"),
        ("gunshot", "gunshot", "test"),
        ("siren", "ambient", "test"),
    }
    for label, class_name, split in expected:
        _write_tone(sesa_root / split / f"{label}_sample.wav")

    records = collect_sesa_records(sesa_root)

    assert {
        (record.source_label, record.class_name, record.split)
        for record in records
    } == expected


def test_explosion_count_warnings_use_requested_minimums(caplog) -> None:
    train_counts = {"gunshot": 100, "explosion": 59, "vehicle": 100, "ambient": 100}
    test_counts = {"gunshot": 20, "explosion": 14, "vehicle": 20, "ambient": 20}

    print_counts(train_counts, test_counts)

    assert "explosion has fewer than 60 training clips (59)." in caplog.text
    assert "explosion has fewer than 15 test clips (14)." in caplog.text


def test_train_cap_balances_ambient_hard_negatives_and_preserves_test_counts(
    tmp_path: Path,
    capsys,
) -> None:
    labels = ["fireworks", "thunderstorm", "door_wood_knock"]
    assert _balanced_quotas(labels, 300) == {
        "door_wood_knock": 100,
        "fireworks": 100,
        "thunderstorm": 100,
    }

    esc50_root = tmp_path / "ESC-50"
    rows = []
    for label in labels:
        for index in range(2):
            filename = f"{label}_{index}.wav"
            rows.append({"category": label, "fold": 1, "filename": filename})
            _write_tone(esc50_root / "audio" / filename)
        test_filename = f"{label}_test.wav"
        rows.append({"category": label, "fold": 5, "filename": test_filename})
        _write_tone(esc50_root / "audio" / test_filename)
    _write_csv(
        esc50_root / "meta" / "esc50.csv",
        ["category", "fold", "filename"],
        rows,
    )

    records = collect_esc50_records(esc50_root)
    train_dir = tmp_path / "prepared" / "data"
    test_dir = tmp_path / "prepared" / "data_test"
    counts = prepare_records(
        records,
        data_dir=train_dir,
        data_test_dir=test_dir,
        max_train_per_class=6,
        dry_run=True,
    )
    output = capsys.readouterr().out

    assert counts["train"]["ambient"] == 6
    assert counts["test"]["ambient"] == 3
    for label in labels:
        assert output.count(f"Would save [train/ambient]: {esc50_root / 'audio' / label}_") == 2
        assert f"Would save [test/ambient]: {esc50_root / 'audio' / (label + '_test.wav')}" in output
    assert not train_dir.exists()
    assert not test_dir.exists()
