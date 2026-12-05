"""Stage 3 - Ethics and bias: on whom does the "at-risk" label fall?

The model never sees gender, age, region, disability or deprivation.
We only use those columns here, to AUDIT the model.

1. Two fairness metrics with 95% bootstrap intervals (1000 resamples):
   * flag rate per group      -> demographic parity gap
   * false-alarm rate (FPR)   -> students who PASSED but were flagged
2. One intersectional subgroup: disability x deprivation.
3. Proxy features: can the inputs reveal the sensitive attribute?
4. Mitigation: a separate threshold for the disadvantaged group, moved
   step by step -> accuracy-versus-fairness trade-off curve.
5. Thesis test: a simulation of what happens if the label itself changes
   the outcome (stigma vs. support).

Run:  python -m src.stage3_fairness
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from src.common import PALETTE, load_features, mean_std, plt, save_fig, save_json
from src.config import MODEL_FEATURES, MODELS_DIR, SEED, SEEDS, TARGET
from src.train import fit, split

N_BOOT = 1000


def group_metrics(y, flag):
    """flag rate, false-positive rate, true-positive rate."""
    y, flag = np.asarray(y), np.asarray(flag)
    neg, pos = y == 0, y == 1
    return {"n": len(y), "flag_rate": flag.mean(),
            "fpr": flag[neg].mean() if neg.any() else np.nan,
            "tpr": flag[pos].mean() if pos.any() else np.nan}


def audit(test, flag, col, rng):
    """Per-group metrics with 95% bootstrap CI + the gap between groups."""
    t = test.assign(flag=flag)
    t = t[t[col] != "unknown"]
    groups = sorted(t[col].unique())
    point = {g: group_metrics(t.loc[t[col] == g, TARGET], t.loc[t[col] == g, "flag"])
             for g in groups}
    boots = {g: {"flag_rate": [], "fpr": []} for g in groups}
    gaps = {"flag_rate": [], "fpr": []}
    y_all, f_all, c_all = t[TARGET].values, t["flag"].values, t[col].values
    for _ in range(N_BOOT):
        b = rng.integers(0, len(t), len(t))
        yb, fb, cb = y_all[b], f_all[b], c_all[b]
        vals = {g: group_metrics(yb[cb == g], fb[cb == g]) for g in groups}
        for g in groups:
            for m in ("flag_rate", "fpr"):
                boots[g][m].append(vals[g][m])
        for m in ("flag_rate", "fpr"):
            v = [vals[g][m] for g in groups]
            gaps[m].append(np.nanmax(v) - np.nanmin(v))
    out = {}
    for g in groups:
        out[g] = {"n": point[g]["n"], "tpr": round(point[g]["tpr"], 3)}
        for m in ("flag_rate", "fpr"):
            lo, hi = np.nanpercentile(boots[g][m], [2.5, 97.5])
            out[g][m] = [round(point[g][m], 3), round(lo, 3), round(hi, 3)]
    gap = {}
    for m in ("flag_rate", "fpr"):
        v = [point[g][m] for g in groups]
        lo, hi = np.percentile(gaps[m], [2.5, 97.5])
        gap[m] = [round(max(v) - min(v), 3), round(lo, 3), round(hi, 3)]
    fr = [point[g]["flag_rate"] for g in groups]
    gap["parity_ratio"] = round(min(fr) / max(fr), 3)   # 4/5 rule: < 0.8 is a warning
    return out, gap


def proxy_check(df):
    """Which inputs carry information about the sensitive attributes?"""
    res = {}
    for col, pos in [("disability", "Y"), ("deprived", "most deprived 30%"),
                     ("age_band", "0-35"), ("gender", "F")]:
        d = df[df[col] != "unknown"]
        y = (d[col] == pos).astype(int)
        uni = {f: round(max(roc_auc_score(y, d[f]), 1 - roc_auc_score(y, d[f])), 3)
               for f in MODEL_FEATURES}
        p = cross_val_predict(LogisticRegression(max_iter=2000),
                              (d[MODEL_FEATURES] - d[MODEL_FEATURES].mean()) / d[MODEL_FEATURES].std(),
                              y, cv=5, method="predict_proba")[:, 1]
        top = max(uni, key=uni.get)
        res[col] = {"all_features_auc": round(roc_auc_score(y, p), 3),
                    "strongest_proxy": top, "strongest_proxy_auc": uni[top],
                    "univariate_auc": uni}
    return res


def tradeoff(model, train, test, col, disadv, ref):
    """Move the threshold of the disadvantaged group from 0.5 towards the value
    that equalises its false-alarm rate with the reference group."""
    def fpr(p, y, t):
        return ((p >= t) & (y == 0)).sum() / max((y == 0).sum(), 1)
    ptr = model.predict_proba(train[MODEL_FEATURES])[:, 1]
    ytr = train[TARGET].values
    gtr = train[col].values
    target = fpr(ptr[gtr == ref], ytr[gtr == ref], 0.5)
    grid = np.linspace(0.3, 0.9, 601)
    t_eq = grid[np.argmin([abs(fpr(ptr[gtr == disadv], ytr[gtr == disadv], t) - target)
                           for t in grid])]

    p = model.predict_proba(test[MODEL_FEATURES])[:, 1]
    y, g = test[TARGET].values, test[col].values
    rows = []
    for a in np.linspace(0, 1, 11):
        thr = np.where(g == disadv, 0.5 + a * (t_eq - 0.5), 0.5)
        flag = p >= thr
        f_d = flag[(g == disadv) & (y == 0)].mean()
        f_r = flag[(g == ref) & (y == 0)].mean()
        rows.append({"alpha": round(a, 2), "threshold_disadv": round(0.5 + a * (t_eq - 0.5), 3),
                     "accuracy": (flag == y).mean(), "fpr_gap": f_d - f_r,
                     "flag_gap": flag[g == disadv].mean() - flag[g == ref].mean(),
                     "tpr_disadv": flag[(g == disadv) & (y == 1)].mean()})
    return pd.DataFrame(rows)


def feedback_simulation(p, groups, effect, seed):
    """If flagged students' chance of failing moves by `effect`, what do we see?

    p      = model probability, used as each student's 'true' risk.
    effect = +0.10 stigma (label discourages), -0.10 support (label helps).
    """
    rng = np.random.default_rng(seed)
    flag = p >= 0.5
    y_no_label = rng.random(len(p)) < p
    y_with = rng.random(len(p)) < np.clip(p + effect * flag, 0, 1)
    out = {"effect": effect, "seed": seed,
           "fail_rate_no_label": y_no_label.mean(), "fail_rate_with_label": y_with.mean(),
           "precision_measured": y_with[flag].mean(),
           "accuracy_measured": (flag == y_with).mean()}
    for g in np.unique(groups):
        m = groups == g
        out[f"extra_fail_per100_{g}"] = 100 * (y_with[m].mean() - y_no_label[m].mean())
    return out


def main():
    df = load_features()
    train, test = split(df)
    model = joblib.load(MODELS_DIR / "at_risk_model.joblib")["model"]
    p = model.predict_proba(test[MODEL_FEATURES])[:, 1]
    flag = (p >= 0.5).astype(int)
    rng = np.random.default_rng(SEED)

    test = test.copy()
    test["disab_x_depr"] = np.where(
        (test["disability"] == "Y") & (test["deprived"] == "most deprived 30%"),
        "disabled & deprived",
        np.where(test["deprived"] == "unknown", "unknown", "everyone else"))
    audits, gaps = {}, {}
    for col in ["disability", "deprived", "age_band", "gender", "region", "disab_x_depr"]:
        audits[col], gaps[col] = audit(test, flag, col, rng)
        print(col, gaps[col])
        if col != "region":
            for g, v in audits[col].items():
                print("   ", g, v)

    # robustness over 5 different splits (gap point estimates)
    split_gaps = []
    for s in SEEDS:
        tr, te = split(df, s)
        m = fit(tr)
        f = m.predict_proba(te[MODEL_FEATURES])[:, 1] >= 0.5
        neg = te[TARGET] == 0
        d = te["disability"] == "Y"
        split_gaps.append({"fpr_gap_disability": f[neg & d].mean() - f[neg & ~d].mean(),
                           "flag_gap_disability": f[d].mean() - f[~d].mean()})
    split_gaps = {k: mean_std([r[k] for r in split_gaps]) for k in split_gaps[0]}
    print("5 splits:", split_gaps)

    # Why do women get more false alarms? Look inside each course module.
    passed = test[test[TARGET] == 0].assign(flag=flag[test[TARGET].values == 0])
    gender_by_module = passed.groupby(["code_module", "gender"])["flag"].mean().unstack().round(3)
    women_share = test.groupby("code_module")["gender"].apply(lambda s: (s == "F").mean()).round(3)
    clicks_median = df.groupby("code_module")["clicks"].median()
    gender_by_module["share_women"] = women_share
    gender_by_module["median_clicks"] = clicks_median
    print(gender_by_module.to_string())

    proxies = proxy_check(df)
    for k, v in proxies.items():
        print("proxy", k, v["all_features_auc"], v["strongest_proxy"], v["strongest_proxy_auc"])

    curve = tradeoff(model, train, test, "disability", "Y", "N")
    print(curve.round(3).to_string(index=False))

    sims = pd.DataFrame([feedback_simulation(p, test["disability"].values, e, s)
                         for e in (-0.10, 0.0, 0.10) for s in SEEDS])
    sim_sum = sims.drop(columns="seed").groupby("effect").agg(["mean", "std"]).round(4)
    print(sim_sum.T.to_string())

    # ---- figures -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    labels, fr, fp = [], [], []
    for col in ["disability", "deprived", "age_band", "gender", "disab_x_depr"]:
        for g, v in audits[col].items():
            labels.append(f"{col}={g}")
            fr.append(v["flag_rate"])
            fp.append(v["fpr"])
    yy = np.arange(len(labels))
    for ax, vals, title in [(axes[0], fr, "Flag rate (share labelled at-risk)"),
                            (axes[1], fp, "False-alarm rate (passed but flagged)")]:
        v = np.array(vals)
        ax.errorbar(v[:, 0], yy, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o",
                    capsize=3, color=PALETTE[3])
        ax.set_yticks(yy)
        ax.set_yticklabels(labels if ax is axes[0] else [], fontsize=7)
        ax.set_title(title + "\n95% bootstrap CI")
    save_fig("s3_fairness_metrics")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(curve["fpr_gap"], curve["accuracy"], "o-", color=PALETTE[0])
    for _, r in curve.iloc[::2].iterrows():
        ax.annotate(f"α={r.alpha:.1f}\nt={r.threshold_disadv:.2f}", (r.fpr_gap, r.accuracy),
                    fontsize=6, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("False-alarm gap (disabled − not disabled)")
    ax.set_ylabel("Overall accuracy")
    ax.set_title("Mitigation: per-group threshold\naccuracy vs. fairness trade-off")
    save_fig("s3_tradeoff_curve")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    eff = sim_sum.index.values
    axes[0].errorbar(eff, sim_sum[("fail_rate_with_label", "mean")],
                     yerr=sim_sum[("fail_rate_with_label", "std")], marker="o", label="fail rate")
    axes[0].errorbar(eff, sim_sum[("precision_measured", "mean")],
                     yerr=sim_sum[("precision_measured", "std")], marker="s",
                     label="measured precision of the flag")
    axes[0].set_xlabel("effect of the label on risk (− support, + stigma)")
    axes[0].legend(fontsize=7)
    axes[0].set_title("Stigma makes the model look BETTER\nwhile more students fail")
    cols = [c for c in sim_sum.columns.get_level_values(0).unique() if c.startswith("extra")]
    for i, c in enumerate(cols):
        axes[1].bar(np.arange(3) + i * 0.35, sim_sum[(c, "mean")], 0.35,
                    yerr=sim_sum[(c, "std")], label=c.replace("extra_fail_per100_", "disability="))
    axes[1].set_xticks(np.arange(3) + 0.17)
    axes[1].set_xticklabels([f"effect {e:+.2f}" for e in eff])
    axes[1].set_ylabel("extra fails per 100 students")
    axes[1].legend(fontsize=7)
    axes[1].set_title("Who pays for the stigma?")
    save_fig("s3_feedback_loop")

    sim_out = {f"{a}_{b}": sim_sum[(a, b)].to_dict() for a, b in sim_sum.columns}
    save_json({"audits": audits, "gaps": gaps, "five_split_gaps": split_gaps,
               "gender_fpr_by_module": gender_by_module.reset_index().to_dict(orient="records"),
               "proxies": proxies, "tradeoff": curve.round(4).to_dict(orient="records"),
               "feedback_simulation": sim_out}, "stage3")


if __name__ == "__main__":
    main()
