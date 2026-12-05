"""Train the early-warning ("at-risk") model and track it with MLflow.

Model: StandardScaler + Logistic Regression. Simple on purpose: every
coefficient can be read and explained. No demographic columns are used.

Run:  python -m src.train
Then: mlflow ui --backend-store-uri sqlite:///mlflow.db   (to browse the runs)
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import load_features, mean_std, save_json
from src.config import MODEL_FEATURES, MODELS_DIR, ROOT, SEED, SEEDS, TARGET

THRESHOLD = 0.5
MODEL_VERSION = "1.0.0"


def split(df, seed=SEED):
    return train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])


def fit(train: pd.DataFrame):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(train[MODEL_FEATURES], train[TARGET])


def scores(model, test):
    p = model.predict_proba(test[MODEL_FEATURES])[:, 1]
    y = test[TARGET]
    return {"auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p >= THRESHOLD),
            "f1": f1_score(y, p >= THRESHOLD)}


def main():
    df = load_features()

    # robustness: 5 different random splits
    runs = [scores(fit(tr), te) for tr, te in (split(df, s) for s in SEEDS)]
    five = {k: mean_std([r[k] for r in runs]) for k in runs[0]}
    print("5 splits:", five)

    train, test = split(df)
    model = fit(train)
    main_scores = scores(model, test)
    coefs = dict(zip(MODEL_FEATURES, model[-1].coef_[0].round(3)))
    print("main split:", main_scores)
    print("coefficients (z-scored inputs):", coefs)

    # reference distribution for drift monitoring = the training data
    reference = train[MODEL_FEATURES].sample(5000, random_state=SEED)
    bundle = {"model": model, "features": MODEL_FEATURES, "threshold": THRESHOLD,
              "version": MODEL_VERSION, "reference": reference}
    joblib.dump(bundle, MODELS_DIR / "at_risk_model.joblib")
    save_json({"five_splits": five, "main_split": main_scores, "coefficients": coefs,
               "n_train": len(train), "n_test": len(test),
               "base_rate": float(df[TARGET].mean())}, "train")

    # ---- MLflow tracking (local folder ./mlruns) -------------------------
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI",
                                               f"sqlite:///{ROOT / 'mlflow.db'}"))
        mlflow.set_experiment("campus-fingerprints")
        with mlflow.start_run(run_name=f"logreg-v{MODEL_VERSION}"):
            mlflow.log_params({"model": "LogisticRegression", "threshold": THRESHOLD,
                               "features": ",".join(MODEL_FEATURES), "seed": SEED,
                               "version": MODEL_VERSION})
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in main_scores.items()})
            for i, r in enumerate(runs):
                mlflow.log_metrics({f"split_{k}": float(v) for k, v in r.items()}, step=i)
            mlflow.log_artifact(str(MODELS_DIR / "at_risk_model.joblib"))
        print("logged to MLflow")
    except ImportError:
        print("mlflow not installed - skipped tracking")
    np.save(MODELS_DIR / "test_index.npy", test.index.values)


if __name__ == "__main__":
    main()
