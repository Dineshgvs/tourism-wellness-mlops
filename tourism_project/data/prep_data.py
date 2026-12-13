"""Data preparation: clean the raw tourism data, split it into train and test sets, and publish the splits.

Cleaning rules are applied before the split. Imputation statistics (if any) are learned from the
training split only, so no information from the test set leaks into training.
"""
import os

import pandas as pd
from huggingface_hub import HfApi
from sklearn.model_selection import train_test_split

RAW_FILE = "tourism_project/data/tourism.csv"
OUT_DIR = "tourism_project/data"
TARGET = "ProdTaken"
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_PITCH_MINUTES = 60  # 99th percentile is ~36 min; the single 127-min record is a data-entry error

HF_USERNAME = os.environ.get("HF_USERNAME", "")
HF_TOKEN = os.environ.get("HF_TOKEN")
DATASET_REPO = f"{HF_USERNAME}/tourism-wellness-dataset"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, row-independent cleaning rules."""
    df = df.copy()
    # 1. Drop the unnamed export index and the customer ID (an identifier, not a predictor)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.drop(columns=["CustomerID"], errors="ignore")
    # 2. Standardise inconsistent category labels
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    # 3. Cap implausible pitch durations
    df["DurationOfPitch"] = df["DurationOfPitch"].clip(upper=MAX_PITCH_MINUTES)
    # 4. Remove exact duplicate records
    return df.drop_duplicates().reset_index(drop=True)


def impute_from_train(train: pd.DataFrame, test: pd.DataFrame):
    """Fill any missing values using statistics computed on the training split only."""
    for col in train.columns:
        if train[col].isna().any() or test[col].isna().any():
            if pd.api.types.is_numeric_dtype(train[col]):
                fill_value = train[col].median()
            else:
                fill_value = train[col].mode().iloc[0]
            train[col] = train[col].fillna(fill_value)
            test[col] = test[col].fillna(fill_value)
    return train, test


def main():
    raw = pd.read_csv(RAW_FILE)
    print(f"Raw shape: {raw.shape}")
    print(f"Missing values in raw data: {int(raw.isna().sum().sum())}")

    df = clean(raw)
    print(f"Cleaned shape: {df.shape} (removed {raw.shape[0] - df.shape[0]} duplicate rows)")

    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    train, test = impute_from_train(train, test)
    print(f"Train: {train.shape}, positive rate {train[TARGET].mean():.3f}")
    print(f"Test:  {test.shape}, positive rate {test[TARGET].mean():.3f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    train.to_csv(f"{OUT_DIR}/train.csv", index=False)
    test.to_csv(f"{OUT_DIR}/test.csv", index=False)
    print(f"Saved splits to {OUT_DIR}/")

    if HF_TOKEN and HF_USERNAME:
        api = HfApi(token=HF_TOKEN)
        api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True)
        for name in ["train", "test"]:
            api.upload_file(
                path_or_fileobj=f"{OUT_DIR}/{name}.csv",
                path_in_repo=f"processed/{name}.csv",
                repo_id=DATASET_REPO,
                repo_type="dataset",
                commit_message=f"Add processed {name} split",
            )
        print(f"Processed splits published to {DATASET_REPO}")
    else:
        print("HF_TOKEN / HF_USERNAME not set - skipping upload of processed splits.")


if __name__ == "__main__":
    main()
