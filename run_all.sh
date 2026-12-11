#!/usr/bin/env bash
# Reproduce every number and figure in the report (about 15 minutes on a laptop CPU).
set -e
export MLFLOW_DISABLE_AGENT_HINT=1
python -m src.data               # data/processed/features.csv
python -m src.stage1_clustering  # Stage 1
python -m src.train              # at-risk model + MLflow run
python -m src.stage2_generative  # Stage 2 (slowest: ~6 min)
python -m src.stage3_fairness    # Stage 3
python -m src.drift              # Stage 4 drift scenarios
pytest -q                        # Stage 4 tests
