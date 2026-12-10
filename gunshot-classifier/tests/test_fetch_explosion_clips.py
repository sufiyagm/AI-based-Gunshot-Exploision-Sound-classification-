"""Tests for explosion-source filtering and Freesound license selection."""

from datasets import Dataset
import pytest

from src.fetch_explosion_clips import (
    HF_REPO_ID,
    REQUIRED_METADATA_FIELDS,
    _validated_repo_filename,
    allowed_freesound_license,
)


def test_hugging_face_repository_metadata_schema_is_explicit() -> None:
    rows = Dataset.from_list(
        [
            {
                "file_name": "data/train/positive_one.wav",
                "label": "explosion",
                "role": "positive",
                "ytid": "source_one",
                "split": "train",
            },
            {
                "file_name": "data/train/positive_two.wav",
                "label": "gunshot",
                "role": "positive",
                "ytid": "source_two",
                "split": "train",
            },
        ]
    )

    assert set(rows.column_names) == REQUIRED_METADATA_FIELDS
    assert HF_REPO_ID == "tnnanh1005/audioset-ver-1"
    assert [
        row["file_name"]
        for row in rows
        if row["label"].strip().casefold() == "explosion"
    ] == ["data/train/positive_one.wav"]


@pytest.mark.parametrize(
    ("license_url", "expected"),
    [
        ("http://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0"),
        ("https://creativecommons.org/licenses/by/3.0/", "CC BY 3.0"),
        ("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0"),
        ("https://creativecommons.org/licenses/by-nc/4.0/", None),
        ("https://creativecommons.org/licenses/by-sa/4.0/", None),
        ("", None),
    ],
)
def test_freesound_license_filter_accepts_only_cc0_or_cc_by(
    license_url: str,
    expected: str | None,
) -> None:
    assert allowed_freesound_license(license_url) == expected


@pytest.mark.parametrize(
    "repo_filename",
    [
        "data/train/positive_sample.wav",
        "../outside.wav",
        "/absolute.wav",
        "data/train/audio.mp3",
        "metadata.csv",
    ],
)
def test_hugging_face_audio_paths_are_validated(repo_filename: str) -> None:
    if repo_filename == "data/train/positive_sample.wav":
        assert _validated_repo_filename(repo_filename) == repo_filename
    else:
        with pytest.raises(ValueError):
            _validated_repo_filename(repo_filename)
