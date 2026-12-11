#!/usr/bin/env bash
# Deploy the API (Dockerfile + src + models) to a Hugging Face Docker Space.
# Usage: ./deploy/deploy_hf_space.sh [space-name]      (needs Docker and a HF token with write access)
set -euo pipefail
cd "$(dirname "$0")/.."
SPACE_NAME="${1:-campus-fingerprints}"

# Only what the Docker image needs, plus the Space README.
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/models"
cp Dockerfile requirements-api.txt .dockerignore "$STAGE/"
cp -r src "$STAGE/src"
find "$STAGE/src" -name __pycache__ -prune -exec rm -rf {} +
cp models/at_risk_model.joblib models/clusterer.joblib "$STAGE/models/"
cp deploy/hf_space_README.md "$STAGE/README.md"

read -r -s -p "Hugging Face token (write): " HF_TOKEN; echo
export HF_TOKEN

# Upload over HTTPS with huggingface_hub (binary .joblib files are refused by plain git push).
docker run --rm -e HF_TOKEN -v "$STAGE":/space:ro -v "$PWD/deploy/hf_upload.py":/hf_upload.py:ro \
  python:3.13-slim sh -c "pip install -q --root-user-action=ignore huggingface_hub 2>&1 | grep -v notice; \
  python /hf_upload.py /space $SPACE_NAME"
