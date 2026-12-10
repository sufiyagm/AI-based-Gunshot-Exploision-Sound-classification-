from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
FEATURES_CSV = PROJECT_DIR / "features" / "esc50_features.csv"
METADATA_CSV = PROJECT_DIR / "data" / "raw" / "esc50" / "meta" / "esc50.csv"
OUTPUT_DIR = PROJECT_DIR / "features" / "splits"

TRAIN_FOLDS = {1, 2, 3, 4}
TEST_FOLD = 5
SAFE_CATEGORIES = {
    "dog",
    "rain",
    "chirping_birds",
    "engine",
    "car_horn",
    "siren",
    "wind",
}


def main() -> None:
    if not FEATURES_CSV.is_file():
        raise FileNotFoundError(f"Feature CSV not found: {FEATURES_CSV}")
    if not METADATA_CSV.is_file():
        raise FileNotFoundError(f"ESC-50 metadata CSV not found: {METADATA_CSV}")

    features = pd.read_csv(FEATURES_CSV)
    metadata = pd.read_csv(METADATA_CSV)

    required_feature_columns = {"filename", "fold", "category"}
    missing_feature_columns = required_feature_columns - set(features.columns)
    if missing_feature_columns:
        raise ValueError(
            "Feature CSV is missing required columns: "
            + ", ".join(sorted(missing_feature_columns))
        )

    required_metadata_columns = {"filename", "fold", "category", "src_file"}
    missing_metadata_columns = required_metadata_columns - set(metadata.columns)
    if missing_metadata_columns:
        raise ValueError(
            "ESC-50 metadata is missing required columns: "
            + ", ".join(sorted(missing_metadata_columns))
        )

    if features.empty:
        raise ValueError("The feature CSV contains no rows.")
    if features["filename"].isna().any():
        raise ValueError("The feature CSV contains a blank filename.")
    if features["filename"].duplicated().any():
        raise ValueError("The feature CSV contains duplicate filenames.")
    if features["category"].isna().any():
        raise ValueError("The feature CSV contains a blank category.")

    categories = set(features["category"].astype(str))
    unexpected_categories = categories - SAFE_CATEGORIES
    if unexpected_categories:
        raise ValueError(
            "The feature CSV contains categories outside the selected safe set: "
            + ", ".join(sorted(unexpected_categories))
        )

    features["fold"] = pd.to_numeric(features["fold"], errors="raise")
    metadata["fold"] = pd.to_numeric(metadata["fold"], errors="raise")

    if (features["fold"] % 1 != 0).any():
        raise ValueError("The feature CSV contains a non-integer fold number.")
    if (metadata["fold"] % 1 != 0).any():
        raise ValueError("The ESC-50 metadata contains a non-integer fold number.")

    features["fold"] = features["fold"].astype(int)
    metadata["fold"] = metadata["fold"].astype(int)

    if not set(features["fold"]).issubset({1, 2, 3, 4, 5}):
        raise ValueError("The feature CSV contains a fold outside 1–5.")

    selected_metadata = metadata.loc[
        metadata["category"].isin(categories),
        ["filename", "fold", "category", "src_file"],
    ].copy()

    if selected_metadata["filename"].duplicated().any():
        raise ValueError("ESC-50 metadata contains duplicate selected filenames.")

    combined = features.merge(
        selected_metadata,
        on="filename",
        how="left",
        suffixes=("", "_metadata"),
        validate="one_to_one",
        indicator=True,
    )

    unmatched = combined["_merge"] != "both"
    if unmatched.any():
        names = combined.loc[unmatched, "filename"].head(5).tolist()
        raise ValueError(f"Some feature rows have no metadata match: {names}")

    if combined["src_file"].isna().any():
        raise ValueError("A selected recording has no ESC-50 source-file ID.")

    fold_mismatch = combined["fold"] != combined["fold_metadata"]
    if fold_mismatch.any():
        raise ValueError("Feature folds do not match the ESC-50 metadata.")

    category_mismatch = combined["category"] != combined["category_metadata"]
    if category_mismatch.any():
        raise ValueError("Feature categories do not match the ESC-50 metadata.")

    folds_per_source = combined.groupby("src_file")["fold"].nunique()
    if (folds_per_source > 1).any():
        raise ValueError("An ESC-50 source recording appears in multiple folds.")

    train = combined.loc[combined["fold"].isin(TRAIN_FOLDS)].copy()
    test = combined.loc[combined["fold"] == TEST_FOLD].copy()

    if train.empty:
        raise ValueError("No training rows were found in folds 1–4.")
    if test.empty:
        raise ValueError("No test rows were found in fold 5.")

    train_sources = set(train["src_file"])
    test_sources = set(test["src_file"])
    overlap = train_sources & test_sources
    if overlap:
        raise ValueError(
            "Source recordings appear in both training and test data: "
            + ", ".join(sorted(overlap))
        )

    columns_to_drop = ["fold_metadata", "category_metadata", "_merge"]
    train = train.drop(columns=columns_to_drop)
    test = test.drop(columns=columns_to_drop)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "esc50_train.csv"
    test_path = OUTPUT_DIR / "esc50_test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    print(f"Feature rows checked: {len(combined)}")
    print("Categories included:", ", ".join(sorted(categories)))
    print("Rows per category:")
    for category in sorted(categories):
        train_count = int((train["category"] == category).sum())
        test_count = int((test["category"] == category).sum())
        print(f"  {category}: train={train_count}, test={test_count}")

    print(f"Training rows (folds 1–4): {len(train)}")
    print(f"Test rows (fold 5): {len(test)}")
    print("Source recordings shared across train and test: 0")
    print(f"Saved training CSV: {train_path}")
    print(f"Saved test CSV: {test_path}")


if __name__ == "__main__":
    main()