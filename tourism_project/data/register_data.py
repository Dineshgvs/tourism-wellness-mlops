"""Data registration: publish the raw tourism dataset to the Hugging Face Hub.

Used by the `register-dataset` GitHub Actions job and by the notebook.
If HF_TOKEN or HF_USERNAME is not set, the upload is skipped and the script still succeeds.
"""
import os

from huggingface_hub import HfApi

RAW_FILE = "tourism_project/data/tourism.csv"
HF_USERNAME = os.environ.get("HF_USERNAME", "")
HF_TOKEN = os.environ.get("HF_TOKEN")
DATASET_REPO = f"{HF_USERNAME}/tourism-wellness-dataset"

assert os.path.exists(RAW_FILE), f"{RAW_FILE} not found - upload tourism.csv to the data folder first."

if not (HF_TOKEN and HF_USERNAME):
    print("HF_TOKEN / HF_USERNAME not set - skipping Hugging Face dataset registration.")
else:
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=DATASET_REPO, repo_type="dataset", exist_ok=True, private=False)
    api.upload_file(
        path_or_fileobj=RAW_FILE,
        path_in_repo="raw/tourism.csv",
        repo_id=DATASET_REPO,
        repo_type="dataset",
        commit_message="Register raw tourism dataset",
    )
    print(f"Raw dataset registered at https://huggingface.co/datasets/{DATASET_REPO}")
