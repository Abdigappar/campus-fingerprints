"""Shared settings: paths, random seeds and the list of features.

Everything that a reader might want to change lives here, so the other
scripts stay short.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_CSV = PROCESSED_DIR / "features.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"

SEED = 42
SEEDS = [0, 1, 2, 3, 4]  # 5 runs for every result that depends on randomness

# We only look at the first 60 days of a course: an "early warning" window.
WINDOW_DAYS = 60

# Behaviour features used for clustering and for the generative models.
ACTIVITY_FEATURES = [
    "log_clicks",          # log(1 + total clicks in the first 60 days)
    "active_days",         # number of days with at least one click
    "log_clicks_per_day",  # log(1 + clicks per active day)
    "first_active_day",    # first day with a click (60 = never)
    "forum_share",         # share of clicks on forums
    "quiz_share",          # share of clicks on quizzes
    "content_share",       # share of clicks on course content pages
]

# Extra columns the at-risk classifier may use (no demographics!).
MODEL_FEATURES = ACTIVITY_FEATURES + [
    "early_score",           # mean score of assessments handed in before day 60
    "n_early_submissions",   # how many assessments were handed in before day 60
    "num_of_prev_attempts",
    "studied_credits",
]

# Sensitive attributes: used ONLY to audit the model, never as inputs.
SENSITIVE = ["gender", "region", "age_band", "disability", "imd_band", "deprived"]

TARGET = "at_risk"  # 1 = final_result is Fail or Withdrawn

for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)
