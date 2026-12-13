"""Clean the registered dataset, split it, and push train/test to the Hugging Face dataset repo.

If HF_TOKEN is set, the raw data is read from the Hub (registered in the previous step).
Otherwise the local copy in the repository is used. Uploads are skipped without a token.
"""
import os

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split

RAW_LOCAL = "tourism_project/data/tourism.csv"
OUT_DIR = "tourism_project/data"
TARGET = "ProdTaken"

token = os.getenv("HF_TOKEN")
api = HfApi(token=token) if token else None

# 1. Load the raw data
if api is not None:
    repo_id = f"{api.whoami()['name']}/tourism-dataset"
    path = hf_hub_download(repo_id=repo_id, filename="tourism.csv", repo_type="dataset", token=token)
    df = pd.read_csv(path)
    print(f"Loaded raw data from {repo_id}")
else:
    df = pd.read_csv(RAW_LOCAL)
    print("HF_TOKEN not set - loaded raw data from the local repository file.")
print("Raw shape:", df.shape)

# 2. Drop the export index and the customer ID (no predictive signal)
drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")] + ["CustomerID"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# 3. Trim text columns and fix inconsistent labels
for col in df.columns:
    if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
        df[col] = df[col].str.strip()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female", "Fe male": "Female"})

# 4. Remove duplicates and rows without a target
before = len(df)
df = df.drop_duplicates()
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)
print(f"Removed {before - len(df)} duplicate / unlabeled rows. Clean shape: {df.shape}")

# 5. Stratified train / test split
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])
print("Train:", train_df.shape, "| Test:", test_df.shape)
print("Purchase rate  train: {:.3f}  test: {:.3f}".format(train_df[TARGET].mean(), test_df[TARGET].mean()))

# 6. Save locally and upload to the dataset repo
os.makedirs(OUT_DIR, exist_ok=True)
train_df.to_csv(f"{OUT_DIR}/train.csv", index=False)
test_df.to_csv(f"{OUT_DIR}/test.csv", index=False)

if api is not None:
    for fname in ["train.csv", "test.csv"]:
        api.upload_file(
            path_or_fileobj=f"{OUT_DIR}/{fname}",
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="dataset",
        )
    print(f"Uploaded train.csv and test.csv to https://huggingface.co/datasets/{repo_id}")
else:
    print("HF_TOKEN not set - skipping upload of train/test splits.")
