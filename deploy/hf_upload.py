"""Create (if needed) a Docker Space and upload the staged folder. Runs inside deploy_hf_space.sh."""
import os
import sys

from huggingface_hub import HfApi

folder, space_name = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repo = f"{user}/{space_name}"
api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(folder_path=folder, repo_id=repo, repo_type="space",
                  commit_message="Deploy Campus Fingerprints API")
print(f"\nSpace: https://huggingface.co/spaces/{repo}")
print(f"API:   https://{user.lower()}-{space_name.lower()}.hf.space/docs  (ready after the build, ~3-5 min)")
