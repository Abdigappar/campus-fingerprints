"""Stage 1 - Unsupervised learning: who are the students, by behaviour?

Steps
1. EDA: feature distributions, correlations, at-risk rate per group.
2. Two clustering methods: K-Means and Agglomerative (Ward).
3. Choose k with 3 criteria: Silhouette, Davies-Bouldin, Calinski-Harabasz
   (plus the elbow curve as a picture).
4. Two dimensionality-reduction methods: PCA and t-SNE.
5. Stability: Adjusted Rand Index over 20 bootstrap samples.
6. A plain-language profile of every cluster.
7. The trap: a null model (one Gaussian blob, no clusters at all) also
   gives "nice" clusters - so a nice picture is not proof.

Run:  python -m src.stage1_clustering
"""
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler

from src.common import PALETTE, load_features, mean_std, plt, save_fig, save_json
from src.config import ACTIVITY_FEATURES, MODELS_DIR, SEED, SEEDS

K_RANGE = range(2, 9)
SAMPLE = 6000          # Silhouette and Ward are O(n^2): use a random sample
N_BOOT = 20


def eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.5))
    for ax, col in zip(axes.ravel(), ACTIVITY_FEATURES + ["early_score"]):
        ax.hist(df[col], bins=40, color=PALETTE[0])
        ax.set_title(col)
    save_fig("s1_eda_histograms")

    plt.figure(figsize=(6, 5))
    corr = df[ACTIVITY_FEATURES + ["early_score", "at_risk"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                annot_kws={"size": 7})
    plt.title("Correlation of features")
    save_fig("s1_eda_correlation")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, col in zip(axes, ["age_band", "disability", "deprived"]):
        r = df.groupby(col)["at_risk"].mean().sort_values()
        ax.barh(r.index.astype(str), r.values, color=PALETTE[3])
        ax.set_title(f"Share Fail/Withdrawn by {col}")
        ax.set_xlim(0, 1)
    save_fig("s1_eda_atrisk_by_group")


def choose_k(X: np.ndarray, idx: np.ndarray) -> dict:
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        lab = km.labels_
        ag = AgglomerativeClustering(k).fit_predict(X[idx])
        rows.append({
            "k": k, "inertia": km.inertia_,
            "km_silhouette": silhouette_score(X[idx], lab[idx]),
            "km_davies_bouldin": davies_bouldin_score(X, lab),
            "km_calinski_harabasz": calinski_harabasz_score(X, lab),
            "agg_silhouette": silhouette_score(X[idx], ag),
            "agg_davies_bouldin": davies_bouldin_score(X[idx], ag),
            "agg_calinski_harabasz": calinski_harabasz_score(X[idx], ag),
        })
    crit = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    axes[0].plot(crit.k, crit.inertia, "o-")
    axes[0].set_title("Elbow (inertia, K-Means)")
    for ax, name, better in zip(axes[1:], ["silhouette", "davies_bouldin", "calinski_harabasz"],
                                ["higher", "lower", "higher"]):
        ax.plot(crit.k, crit[f"km_{name}"], "o-", label="K-Means")
        ax.plot(crit.k, crit[f"agg_{name}"], "s--", label="Ward")
        ax.set_title(f"{name} ({better} = better)")
        ax.set_xlabel("k")
    axes[1].legend()
    save_fig("s1_choose_k")
    return crit


def bootstrap_ari(X, idx, k, ref_km, ref_ag):
    """Refit on 20 bootstrap samples, compare labels with the reference."""
    rng = np.random.default_rng(SEED)
    km_ari, ag_ari = [], []
    Xs = X[idx]
    for _ in range(N_BOOT):
        b = rng.choice(len(X), len(X), replace=True)
        km = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(X[b])
        km_ari.append(adjusted_rand_score(ref_km, km.predict(X)))

        bs = rng.choice(len(Xs), len(Xs), replace=True)
        lab = AgglomerativeClustering(k).fit_predict(Xs[bs])
        nc = NearestCentroid().fit(Xs[bs], lab)
        ag_ari.append(adjusted_rand_score(ref_ag, nc.predict(Xs)))
    return np.array(km_ari), np.array(ag_ari)


def name_clusters(prof: pd.DataFrame) -> dict:
    """Give each cluster a short human name from its average behaviour."""
    names = {}
    for c, r in prof.iterrows():
        if r["clicks"] < 40:
            names[c] = "Ghosts (almost never log in)"
        elif r["first_active_day"] > 12:
            names[c] = "Late starters"
        elif r["quiz_share"] >= 0.30:
            names[c] = "Quiz-focused"
        elif r["forum_share"] >= 0.35:
            names[c] = "Forum socialisers"
        elif r["active_days"] >= 30:
            names[c] = "Steady high-engagement"
        else:
            names[c] = "Light content readers"
    # make names unique
    seen = {}
    for c, n in names.items():
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[c] = f"{n} {seen[n]}"
    return names


def null_model(X, idx, k):
    """Data with the same mean and covariance but NO cluster structure."""
    out = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Z = rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X))
        km = KMeans(k, n_init=10, random_state=s).fit(Z)
        ari = []
        for _ in range(5):
            b = rng.choice(len(Z), len(Z), replace=True)
            km2 = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(Z[b])
            ari.append(adjusted_rand_score(km.labels_, km2.predict(Z)))
        out.append({"silhouette": silhouette_score(Z[idx], km.labels_[idx]),
                    "davies_bouldin": davies_bouldin_score(Z, km.labels_),
                    "bootstrap_ari": float(np.mean(ari))})
    last_Z, last_lab = Z, km.labels_
    return pd.DataFrame(out), last_Z, last_lab


def main():
    df = load_features()
    eda(df)

    scaler = StandardScaler().fit(df[ACTIVITY_FEATURES])
    X = scaler.transform(df[ACTIVITY_FEATURES])
    idx = np.random.default_rng(SEED).choice(len(X), SAMPLE, replace=False)

    crit = choose_k(X, idx)
    # k=2 only separates "never logged in" from everyone else - we know that
    # without ML. Among k>=3 we pick the k most criteria agree on.
    c3 = crit[crit.k >= 3]
    votes = [int(c3.loc[c3.km_silhouette.idxmax(), "k"]),
             int(c3.loc[c3.km_davies_bouldin.idxmin(), "k"]),
             int(c3.loc[c3.km_calinski_harabasz.idxmax(), "k"])]
    k = max(set(votes), key=votes.count)
    print("k votes (silhouette, DB, CH):", votes, "-> k =", k)

    km = KMeans(k, n_init=10, random_state=SEED).fit(X)
    labels = km.labels_
    ag_labels = AgglomerativeClustering(k).fit_predict(X[idx])
    agree = adjusted_rand_score(labels[idx], ag_labels)

    # seeds: how much does K-Means change with the random start?
    seed_ari = [adjusted_rand_score(labels, KMeans(k, n_init=10, random_state=s).fit_predict(X))
                for s in SEEDS]
    km_ari, ag_ari = bootstrap_ari(X, idx, k, labels, ag_labels)

    # ---- profiles ----------------------------------------------------------
    df["cluster"] = labels
    prof = df.groupby("cluster").agg(
        size=("id_student", "size"), clicks=("clicks", "median"),
        active_days=("active_days", "mean"), first_active_day=("first_active_day", "mean"),
        forum_share=("forum_share", "mean"), quiz_share=("quiz_share", "mean"),
        content_share=("content_share", "mean"), early_score=("early_score", "mean"),
        at_risk_rate=("at_risk", "mean"))
    prof["share"] = prof["size"] / prof["size"].sum()
    names = name_clusters(prof)
    prof["name"] = prof.index.map(names)
    print(prof.round(2).to_string())

    # ---- dimensionality reduction -----------------------------------------
    pca = PCA(random_state=SEED).fit(X)
    P = pca.transform(X)[:, :2]
    T = TSNE(2, perplexity=30, random_state=SEED, init="pca").fit_transform(X[idx])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].bar(range(1, len(ACTIVITY_FEATURES) + 1), pca.explained_variance_ratio_,
                color=PALETTE[0])
    axes[0].plot(range(1, len(ACTIVITY_FEATURES) + 1),
                 np.cumsum(pca.explained_variance_ratio_), "ko-")
    axes[0].set_title("PCA explained variance")
    for c in range(k):
        m = labels[idx] == c
        axes[1].scatter(P[idx][m, 0], P[idx][m, 1], s=3, color=PALETTE[c], label=names[c])
        axes[2].scatter(T[m, 0], T[m, 1], s=3, color=PALETTE[c])
    axes[1].set_title("PCA (first 2 components)")
    axes[2].set_title("t-SNE (perplexity 30)")
    axes[1].legend(markerscale=4, fontsize=7)
    save_fig("s1_pca_tsne")

    # t-SNE perplexity: distances and sizes are not trustworthy
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, perp in zip(axes, [5, 30, 100]):
        Tp = TSNE(2, perplexity=perp, random_state=SEED, init="pca").fit_transform(X[idx[:3000]])
        ax.scatter(Tp[:, 0], Tp[:, 1], s=3, c=[PALETTE[c] for c in labels[idx[:3000]]])
        ax.set_title(f"t-SNE perplexity={perp}")
    save_fig("s1_tsne_perplexity")

    # cluster profile heatmap (z-scores)
    z = pd.DataFrame(X, columns=ACTIVITY_FEATURES).groupby(labels).mean()
    z.index = [names[c] for c in z.index]
    plt.figure(figsize=(8, 3.2))
    sns.heatmap(z, annot=True, fmt=".1f", cmap="RdBu_r", center=0)
    plt.title("Cluster profiles (average z-score of each feature)")
    save_fig("s1_cluster_profiles")

    # at-risk rate by cluster
    plt.figure(figsize=(6, 2.8))
    p = prof.sort_values("at_risk_rate")
    plt.barh(p["name"], p["at_risk_rate"], color=PALETTE[3])
    plt.xlabel("share Fail or Withdrawn")
    plt.xlim(0, 1)
    plt.title("Outcome by behaviour cluster (outcome was NOT used to cluster)")
    save_fig("s1_atrisk_by_cluster")

    # ---- the trap: null model ---------------------------------------------
    null, Z, zlab = null_model(X, idx, k)
    real_sil = silhouette_score(X[idx], labels[idx])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    Pz = PCA(2).fit_transform(Z)
    for c in range(k):
        m = zlab[idx] == c
        axes[0].scatter(Pz[idx][m, 0], Pz[idx][m, 1], s=3, color=PALETTE[c])
    axes[0].set_title(f"Null model: one Gaussian blob, K-Means k={k}\n"
                      f"silhouette={null.silhouette.mean():.2f} - looks 'clean'")
    axes[1].bar(["real data", "null model"], [real_sil, null.silhouette.mean()],
                yerr=[0, null.silhouette.std(ddof=1)], color=[PALETTE[0], PALETTE[7]])
    axes[1].set_title("Silhouette: real vs. no-structure data")
    save_fig("s1_null_model")

    # ---- save ---------------------------------------------------------------
    joblib.dump({"scaler": scaler, "kmeans": km, "names": names},
                MODELS_DIR / "clusterer.joblib")
    df[["code_module", "code_presentation", "id_student", "cluster"]].to_csv(
        MODELS_DIR / "cluster_labels.csv", index=False)
    res = {
        "k": k, "k_votes_silhouette_db_ch": votes,
        "criteria": crit.round(4).to_dict(orient="records"),
        "kmeans_vs_ward_ari": agree,
        "kmeans_seed_ari": mean_std(seed_ari),
        "bootstrap_ari_kmeans": mean_std(km_ari),
        "bootstrap_ari_ward": mean_std(ag_ari),
        "pca_explained_2d": float(pca.explained_variance_ratio_[:2].sum()),
        "silhouette_real": real_sil,
        "null_silhouette": mean_std(null.silhouette),
        "null_davies_bouldin": mean_std(null.davies_bouldin),
        "null_bootstrap_ari": mean_std(null.bootstrap_ari),
        "profiles": prof.round(3).reset_index().to_dict(orient="records"),
    }
    save_json(res, "stage1")
    for key in ["kmeans_vs_ward_ari", "kmeans_seed_ari", "bootstrap_ari_kmeans",
                "bootstrap_ari_ward", "silhouette_real", "null_silhouette",
                "null_bootstrap_ari", "pca_explained_2d"]:
        print(key, res[key])


if __name__ == "__main__":
    main()
