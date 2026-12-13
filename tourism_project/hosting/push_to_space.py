"""Hosting: create (if needed) and update the Hugging Face Space that serves the Streamlit app."""
import os

from huggingface_hub import HfApi

HF_USERNAME = os.environ.get("HF_USERNAME", "")
HF_TOKEN = os.environ.get("HF_TOKEN")
SPACE_REPO = f"{HF_USERNAME}/tourism-wellness-app"
DEPLOY_DIR = "tourism_project/deployment"

if not (HF_TOKEN and HF_USERNAME):
    print("HF_TOKEN / HF_USERNAME not set - skipping deployment to Hugging Face Spaces.")
else:
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=SPACE_REPO, repo_type="space", space_sdk="streamlit", exist_ok=True)
    api.upload_folder(
        folder_path=DEPLOY_DIR,
        repo_id=SPACE_REPO,
        repo_type="space",
        commit_message="Deploy Wellness Tourism Package predictor",
        ignore_patterns=["__pycache__/*"],
    )
    print(f"Space updated: https://huggingface.co/spaces/{SPACE_REPO}")
