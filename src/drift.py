"""Drift monitoring: PSI and the Kolmogorov-Smirnov test.

PSI (Population Stability Index), per feature, 10 quantile bins of the
reference data:   PSI = sum( (cur% - ref%) * ln(cur% / ref%) )
  < 0.10  stable  |  0.10-0.25  moderate shift  |  > 0.25  major shift

KS test: largest gap between the two cumulative distributions. With
thousands of rows even tiny shifts give p < 0.05, so we also require the
KS statistic to be > 0.1 before we call it drift.

Run:  python -m src.drift      (simulates 4 scenarios)
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_MODERATE, PSI_MAJOR = 0.10, 0.25
KS_STAT_MIN = 0.10


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features) -> dict:
    out = {}
    for f in features:
        p = psi(reference[f], current[f])
        ks = ks_2samp(reference[f], current[f])
        status = "major" if p > PSI_MAJOR else "moderate" if p > PSI_MODERATE else "stable"
        out[f] = {"psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
                  "ks_p": float(ks.pvalue), "status": status,
                  "ks_drift": bool(ks.pvalue < 0.05 and ks.statistic > KS_STAT_MIN)}
    return out


def alert(report: dict) -> bool:
    return any(v["status"] == "major" or v["ks_drift"] for v in report.values())


def main():
    import joblib
    from sklearn.metrics import accuracy_score

    from src.common import load_features, plt, save_fig, save_json
    from src.config import MODEL_FEATURES, MODELS_DIR, SEED, TARGET
    from src.train import split

    bundle = joblib.load(MODELS_DIR / "at_risk_model.joblib")
    model, ref = bundle["model"], bundle["reference"]
    df = load_features()
    _, test = split(df)
    rng = np.random.default_rng(SEED)

    scen = {}
    # 0) no change: new students from the same population
    scen["0_no_change"] = test.copy()
    # 1) data drift: the university launches a mobile app; app clicks are not
    #    logged, so recorded clicks fall by half (behaviour is the same!)
    s1 = test.copy()
    s1["log_clicks"] = np.log1p(np.expm1(s1["log_clicks"]) * 0.5)
    s1["log_clicks_per_day"] = np.log1p(np.expm1(s1["log_clicks_per_day"]) * 0.5)
    scen["1_mobile_app_logging"] = s1
    # 2) population drift: next year mostly low-click modules (BBB, GGG) enrol
    s2 = test[test["code_module"].isin(["BBB", "GGG"])]
    scen["2_new_course_mix"] = s2
    # 3) concept drift: a new tutoring programme rescues 25% of at-risk
    #    students. Inputs look the same, but the outcome changed.
    s3 = test.copy()
    flip = (s3[TARGET] == 1) & (rng.random(len(s3)) < 0.25)
    s3.loc[flip, TARGET] = 0
    scen["3_concept_drift_tutoring"] = s3

    results = {}
    for name, cur in scen.items():
        rep = drift_report(ref, cur, MODEL_FEATURES)
        p = model.predict_proba(cur[MODEL_FEATURES])[:, 1]
        results[name] = {
            "alert": alert(rep), "max_psi": max(v["psi"] for v in rep.values()),
            "n_features_drifting": sum(v["status"] != "stable" or v["ks_drift"]
                                       for v in rep.values()),
            "flag_rate": float((p >= 0.5).mean()),
            "accuracy": float(accuracy_score(cur[TARGET], p >= 0.5)),
            "true_at_risk_rate": float(cur[TARGET].mean()),
            "features": rep}
        print(f"{name:28s} alert={results[name]['alert']!s:5s} "
              f"maxPSI={results[name]['max_psi']:.3f} flag_rate={results[name]['flag_rate']:.3f} "
              f"true_rate={results[name]['true_at_risk_rate']:.3f} acc={results[name]['accuracy']:.3f}")

    fig, ax = plt.subplots(figsize=(9, 3.4))
    names = list(results)
    w = 0.2
    for i, f in enumerate(["log_clicks", "active_days", "early_score", "studied_credits"]):
        ax.bar(np.arange(len(names)) + i * w, [results[n]["features"][f]["psi"] for n in names],
               w, label=f)
    ax.axhline(PSI_MAJOR, ls="--", c="r", lw=1)
    ax.axhline(PSI_MODERATE, ls=":", c="orange", lw=1)
    ax.set_xticks(np.arange(len(names)) + 1.5 * w)
    ax.set_xticklabels([n[2:].replace("_", " ") for n in names], fontsize=8)
    ax.set_ylabel("PSI")
    ax.set_title("Drift scenarios (red line = major drift 0.25). Concept drift is invisible to PSI.")
    ax.legend(fontsize=7)
    save_fig("s4_drift_psi")
    save_json(results, "drift")


if __name__ == "__main__":
    main()
