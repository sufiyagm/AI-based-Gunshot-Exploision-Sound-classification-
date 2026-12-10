"""
extract_features_batch.py

Turns many ESC-50 recordings into ONE table of numbers (a CSV file).
Each row = one recording. Each column = one feature, plus the label.
"""

from pathlib import Path

import librosa
import numpy as np
import pandas as pd

# ----- Settings (easy to change later) -----
PROJECT = Path(__file__).resolve().parent
AUDIO_DIR = PROJECT / "data" / "raw" / "esc50" / "audio"
META_CSV = PROJECT / "data" / "raw" / "esc50" / "meta" / "esc50.csv"
OUTPUT_CSV = PROJECT / "features" / "esc50_features.csv"

CATEGORIES = ["dog", "rain", "chirping_birds", "engine", "siren"]
SAMPLE_RATE = 22050   # every clip is converted to this rate
N_MFCC = 13           # number of MFCC coefficients

# ----- Names for the 29 feature columns -----
FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i}_std" for i in range(N_MFCC)]
    + ["centroid_mean", "zcr_mean", "rms_mean"]
)


def extract_features(path: Path) -> np.ndarray:
    """Load one audio file and return its 29 summary numbers."""
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)   # shape (13, frames)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)  # shape (1, frames)
    zcr = librosa.feature.zero_crossing_rate(y)               # shape (1, frames)
    rms = librosa.feature.rms(y=y)                            # shape (1, frames)

    # Squash "over time" into single numbers: average and spread.
    return np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        [centroid.mean(), zcr.mean(), rms.mean()],
    ])


def main() -> None:
    meta = pd.read_csv(META_CSV)
    meta = meta[meta["category"].isin(CATEGORIES)].reset_index(drop=True)
    print(f"Clips selected: {len(meta)} from categories {CATEGORIES}")

    rows = []
    for number, record in meta.iterrows():
        audio_path = AUDIO_DIR / record["filename"]
        try:
            features = extract_features(audio_path)
        except Exception as error:  # skip a broken file instead of crashing
            print(f"  skipped {record['filename']}: {error}")
            continue
        rows.append([record["filename"], record["fold"], record["category"], *features])
        if (number + 1) % 20 == 0:
            print(f"  processed {number + 1}/{len(meta)}")

    table = pd.DataFrame(rows, columns=["filename", "fold", "category", *FEATURE_NAMES])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_CSV, index=False)

    print("\nDone!")
    print("Table shape (rows, columns):", table.shape)
    print("\nClips per category:")
    print(table["category"].value_counts())
    print("\nFirst 3 rows (a few columns):")
    print(table[["filename", "category", "mfcc0_mean", "centroid_mean", "rms_mean"]].head(3))
    print(f"\nSaved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()