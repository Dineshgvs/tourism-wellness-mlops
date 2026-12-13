"""Register the raw tourism dataset on the Hugging Face Hub (dataset repo).

If HF_TOKEN is not set, the upload is skipped so the script can run anywhere.
"""
import os

from huggingface_hub import HfApi

RAW_FILE = "tourism_project/data/tourism.csv"
token = os.getenv("HF_TOKEN")

if not token:
    print("HF_TOKEN not set - skipping dataset registration.")
else:
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/tourism-dataset"
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=RAW_FILE,
        path_in_repo="tourism.csv",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Register raw tourism dataset",
    )
    print(f"Uploaded tourism.csv to https://huggingface.co/datasets/{repo_id}")
